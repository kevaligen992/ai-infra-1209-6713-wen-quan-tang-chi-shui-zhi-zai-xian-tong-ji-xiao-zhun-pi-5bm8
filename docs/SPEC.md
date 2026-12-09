# 温泉汤池预约精排与泉质打散换水时效重排 规格契约 (`SPEC`)

## 1. 数据契约与字段规格

### 1.1 旅客预约上下文 (`BatherBookingContext`)
| 字段 | 类型 | 约束与单位 | 默认/说明 |
|---|---|---|---|
| `request_id` | `str` | 非空字符串 | 预约请求唯一标识 |
| `guest_id` | `str` | 非空字符串 | 旅客标识 |
| `query_text` | `str` | UTF-8 文本 | 用于计算领域意图分 `spa_intent_score ∈ [0, 1]` |
| `mineral_preference` | `str` | `{sulfur, bicarbonate, radon, saline, any}` | 支持常见中英文别名归一 |
| `temp_min_c`, `temp_max_c` | `float` | `25.0 <= temp_min_c <= temp_max_c <= 50.0` (℃) | 舒适水温区间 |
| `crowd_tolerance` | `float` | `[0.0, 1.0]` | 占用率容忍阈值 |
| `booking_utc` | `datetime` | 必须含时区偏移并转为 UTC | 拒绝无时区 naive 时间戳 |
| `target_slots` | `int` | `[1, 50]` | 终排单目标展示槽位数 |

### 1.2 候选汤池记录 (`PoolCandidate`)
| 字段 | 类型 | 约束与单位 | 说明 |
|---|---|---|---|
| `pool_id`, `pool_name` | `str` | 非空且 `pool_id` 批内唯一 | 重复或非法记录隔离至 `rejected_pools` |
| `mineral_type` | `str` | `{sulfur, bicarbonate, radon, saline}` | 不允许为 `any` |
| `mineral_ppm` | `float` | 有限实数 `[0.0, 500000.0]` (mg/L) | 矿物质总溶固含量 |
| `water_temp_c` | `float` | 有限实数 `[10.0, 65.0]` (℃) | 池水实时温度 |
| `occupancy_ratio` | `float` | 有限实数 `[0.0, 1.5]` | 在池人数 / 额定容量 |
| `base_logit` | `float` | 有限实数 `[-1000.0, 1000.0]` | 上游召回粗排分值 |
| `latest_refill_utc` | `datetime` | 显式时区并转为 UTC | 最近一次新注水完成时刻 |
| `drain_windows` | `list[DrainWindowSpec]` | `refill_end_utc > drain_start_utc` | 清池换水关闭区间 |
| `valid_mask` | `bool` | 默认 `True` | `False` 表示动态填充槽位，精排与统计全程屏蔽 |

## 2. 核心数学公式与数值容限

1. **Welford 在线均值与方差**（`mineral_welford`）：
   - 递推更新：`delta = x_n - mu_{n-1}`，`mu_n = mu_{n-1} + delta / n`，`M2_n = max(0, M2_{n-1} + delta * (x_n - mu_n))`。
   - 总体方差：`var = M2_n / n`；安全标准差：`std = sqrt(var + eps)`，默认 `eps = 1e-8`。
   - 误差容限：相对 `Decimal` 精确参考均值误差 `< 1e-9`，方差误差 `< 1e-6`。
2. **温度缩放平移 Softmax 与 Helmholtz 自由能**（`soak_fine_score`）：
   - 仅在 `valid_mask == True` 下标集合 $V$ 上取 `m = max_{i in V}(logit_i / T)`：
     `logsumexp = m + log(sum_{i in V} exp(logit_i / T - m))`
     `p_i = exp(logit_i / T - logsumexp)`，`E(x) = -T * logsumexp`
   - 概率守恒：`Decimal` 量子化至 `0.00000001` 后总和严格等于 `1.00000000`。
   - 拒识条件：`spa_intent_score < min_spa_intent_score`（返回 `OOD_NON_SPA_REJECTED`）或 `E(x) > ood_energy_threshold`（返回 `OOD_HIGH_FREE_ENERGY`）。
   - 批不变性：`batch=1` 与含填充项的多条批推理逐项分值误差 `< 1e-9`。
3. **Hamilton 最大余额配额**（`spring_div_mix`）：
   - 精确配额 `q_k = floor(target_slots * share_k / sum(share))`，剩余名额按小数余数降序、泉质名字典序升序补齐，断言 `sum(q_k) == target_slots`。
4. **半开清池区间与指数鲜度衰减**（`refill_time_rerank`）：
   - 排除条件：`drain_start_utc <= booking_utc < refill_end_utc`（半开区间 `[drain_start, refill_end)`）。
   - 鲜度权重：`w_fresh = exp(-ln(2) * max(0, age_hours) / half_life_hours)`；若 `age_hours > max_stale_hours` 则以 `EXCLUDED_STALE_WATER` 剔除。

## 3. 版本传播与错误码表
- **配置指纹**：`config_hash = sha256(canonical_json(policy_payload))`。
- **级联失效路径**：`spring_cfg_vault` 事务发布/回滚后写入 `spring_policy_head`，删除 `spring_stage_cache` 中旧指纹条目，并触发 `soak_fine_score`、`refill_time_rerank` 与 `soak_rank_audit` 的内存缓存清理。
- **典型错误码**：
  - `ERR_INVALID_TEMP_RANGE`：最小温度高于最大温度
  - `ERR_NAIVE_TIMESTAMP`：时间戳缺失 UTC 或偏移声明
  - `ERR_STALE_POLICY_VERSION`：乐观锁期望版本号与当前生效版本号不匹配（HTTP 409）
  - `ERR_CONFIG_HASH_MISMATCH`：归档阶段传入了过期配置指纹的中间结果
  - `ERR_ATOMIC_EXPORT_FAILED`：原子导出目标目录不可写

## 4. 预约入口批不变性、重试幂等、内存预算与临时闭池分诊

### 4.1 候补汤池拆批/乱序/空槽不变性（`booking_entry`）
- 入口接受四种等价布局：池记录数组；分片数组 `[[...], ...]`；`{"batches|shards|waitlist_batches": [...]}`；以及在任意位置插入的空槽（`None`、`{}`）与 `valid_mask=False` 动态填充槽。
- 所有布局先归并为同一规范逻辑批：坏行/重复 `pool_id` 隔离至 `rejected_pools`，空槽计数跳过，掩码槽全程屏蔽；有效池按 `pool_id` 升序规范化以保证浮点归约位稳定。
- 泉质分（Welford `z_mineral_ppm/z_temp_delta_c/z_occupancy_ratio`）使用**整批单一 Welford 银行**（或经 `merge_welford_banks` 合并各分片累加器，Chan 并行公式），再冻结变换所有池；`normalization="policy_priors"` 时改用策略冻结先验，与主引擎路径一致。
- 不变式：同一请求在「整批 / 乱序 / 分批 / 夹空槽」下，各有效池泉质分逐项一致（容差 `1e-12`），`final_pool_ids` 终排名单严格相同，`invariant_fingerprint` 相同。

### 4.2 已发排单超时重试幂等
- `slate_id = SLATE-<sha256(request_id|config_hash|booking_utc[|scope])[:16]>` 为确定性身份；归档表对 `slate_id` 只插入一次（`ON CONFLICT DO NOTHING` 等价的先查后插事务）。
- 超时重试（同请求体/同 `slate_id`）不得覆盖原件：首条记录的 `payload_json` 与 `created_utc` 保持不变，服务层返回从原件重建的 `SlateAuditBundle` 并置 `idempotent_replay=true`；HTTP 响应头 `X-Idempotent-Replay: true`。
- 临时闭池改派（reroute）使用独立 `idempotency_scope=temp-closure:<closure_id>`，与常规排单分账去重。

### 4.3 万笔周末预约评分内存预算
- `run_weekend_scoring_batch(request_count=10000)` 以生成器逐笔流式执行解析→精排→打散→换水重排，不保留逐笔结果（仅紧凑 `StreamScoreRow` 聚合、计数与滚动 checksum），不写 SQLite、不启用阶段缓存。
- 验收口径：`tracemalloc` 峰值 Python 分配 `< 32 MiB`（实测约 `0.8 MiB`）；CLI `bench` 输出 `peak_tracemalloc_mb/peak_memory_mb/peak_rss_mb/within_memory_limit`，默认上限 `memory_limit_mb=32`。

### 4.4 清池规则并发回滚与版本快照
- 每次排单在入口处一次性解析当前生效 `RankingPolicyConfig`（含 `cleaning_windows` 与 `config_hash`），全管线与归档绑定同一快照；回滚提交后的新请求必然读到回滚目标版本，失效钩子清空三阶段缓存与有界 LRU。
- 不变式：绑定闭池修订 `config_hash` 的任何终排单都不得包含该闭池（半开区间 `[drain_start, refill_end)` 命中）；回滚到无该闭池规则的版本后，新排单使用回滚规则。`fault-replay` 以多线程发布/回滚风暴 + 排单线程确定性复放并全量扫描归档校验。

### 4.5 临时闭池分诊（不等整批复核即可开场）
- 临时闭池是带 `closure_id/pool_id/[drain_start, refill_end)` 的运维覆盖层，不修改策略版本与 `config_hash`，通过 `extra_cleaning_windows` 叠加到换水过滤。
- 逐预约判定：闭池时刻不覆盖预约 `booking_utc`，或闭池不在该预约当前终排单中 → `ISSUE_NOW`（照常归档发单）；命中且在单中，`mode=classify` → `HOLD_REVIEW`，`mode=reroute` → 叠加闭池重排，有替代槽则 `REROUTED` 并归档改派单，无替代 → `HOLD_REVIEW/NO_REPLACEMENT_AVAILABLE`；请求非法 → `INVALID_REQUEST` 隔离不阻塞整批。
- 报告字段：`ClosureTriageReport{total_requests, issue_now_count, hold_review_count, rerouted_count, invalid_request_count, decisions[]}`。

### 4.6 新增错误码
- `ERR_INVALID_WAITLIST_LAYOUT` / `ERR_INVALID_WAITLIST_SLOT` / `ERR_NO_VALID_WAITLIST_POOLS`：候补入口布局非法或无有效池。
- `ERR_INVALID_NORMALIZATION`：泉质归一化模式不在 `{whole_batch, policy_priors}`。
- `ERR_INVALID_CLOSURE` / `ERR_EMPTY_CLOSURE_WINDOW` / `ERR_INVALID_TRIAGE_MODE` / `ERR_INVALID_TRIAGE_REQUESTS`：临时闭池或分诊载荷非法。
- `ERR_INVALID_BATCH_PAYLOAD`：批量评分请求缺少 `requests`/`pools` 数组。
