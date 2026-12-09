> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 温泉汤池预约精排与泉质打散换水时效重排 (`hotspring_pool_rank`)

基于 Python 3.11 纯标准库实现的康养温泉汤池预约精排、泉质滑动打散配额与清池换水时效重排引擎。

## 核心特性
- **纯标准库零依赖**：仅使用 Python 3.11 标准库（`http.server`、`sqlite3`、`decimal`、`dataclasses`、`argparse`、`unittest`），开箱离线运行。
- **七个物理隔离业务子包**：
  - `bather_ctx_in`：康养旅客泉质偏好、温区、拥挤度容忍与多时区 UTC 预约请求解析。
  - `mineral_welford`：单趟 Welford 在线均值/方差归一化（`sqrt(var + eps)` 防常数除零与大偏置抵消）。
  - `soak_fine_score`：平移 LogSumExp/Softmax 温度校准精排、`Decimal` 概率和为 `1` 校验、Helmholtz 自由能 OOD 拒识与严格批不变性。
  - `spring_div_mix`：滑动窗口同泉质防连屏交错与 Hamilton 最大余额配额守恒。
  - `refill_time_rerank`：半开区间 `[drain_start, refill_end)` 清池换水窗口过滤与指数换水鲜度衰减重排。
  - `spring_cfg_vault`：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁的策略版本发布/回滚及 `config_hash` 级联失效。
  - `soak_rank_audit`：绑定 `config_hash` 的终排单归档台账与 `NamedTemporaryFile + os.replace` 原子导出。
  - `booking_entry`：预约入口层——候补汤池乱序/分批/夹空槽的整批 Welford 合并与严格批不变性、万笔周末预约流式评分（峰值内存 ≤32MB）、超时重试幂等归档、清池规则并发回滚对抗重放，以及临时闭池的分批分诊（未受影响预约照常发单）。

## 快速运行
```bash
# 运行全套单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行周末正常样例与退化边界样例
PYTHONPATH=src python3 -m hotspring_pool_rank.cli demo
PYTHONPATH=src python3 -m hotspring_pool_rank.cli degraded

# 候补汤池拆批/乱序/夹空槽不变性、万笔内存压测、对抗重放与临时闭池分诊
PYTHONPATH=src python3 -m hotspring_pool_rank.cli waitlist --request-file req.json --waitlist-file waitlist.json
PYTHONPATH=src python3 -m hotspring_pool_rank.cli bench --count 10000
PYTHONPATH=src python3 -m hotspring_pool_rank.cli fuzz --cases 120
PYTHONPATH=src python3 -m hotspring_pool_rank.cli fault-replay
PYTHONPATH=src python3 -m hotspring_pool_rank.cli triage --closure-file closure.json --requests-file requests.json --pools-file pools.json

# 启动 HTTP 服务（默认端口 8000，Docker Compose 映射 19213:8000）
PYTHONPATH=src python3 -m hotspring_pool_rank.server
```

## HTTP 接口
- `GET /healthz`：健康状态、当前策略版本与 `config_hash`
- `GET /routes`：支持路由清单
- `POST /api/spring/rank`：执行精排、泉质打散与换水时效重排并返回终排单（超时重试同 `slate_id` 幂等返回原件，响应头 `X-Idempotent-Replay`）
- `POST /api/spring/rank/waitlist`：候补汤池以整批/分片/乱序/夹空槽传入，泉质分与终排名单与整批一致（别名 `/api/spring/waitlist`、`/api/spring/booking/entry`）
- `POST /api/spring/rank/batch`：万笔周末预约的内存流式评分摘要（别名 `/api/spring/booking/batch`）
- `POST /api/spring/closure/triage`：临时闭池分诊，返回 `ISSUE_NOW` / `REROUTED` / `HOLD_REVIEW` 逐预约判定（别名 `/api/spring/triage`）
- `POST /api/spring/policy/publish`：带乐观锁版本号的权重/换水窗发布
- `POST /api/spring/policy/rollback`：带乐观锁版本号的策略回滚
- `GET /api/spring/audit`：查询已归档终排单与多样性/鲜度统计摘要
