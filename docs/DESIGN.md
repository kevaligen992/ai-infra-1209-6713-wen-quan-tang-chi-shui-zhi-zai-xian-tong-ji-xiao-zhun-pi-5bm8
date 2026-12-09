# 温泉汤池预约精排与泉质打散换水时效重排 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- 工程定位：面向周末康养温泉预约场景，串联特征稳健归一化、平移校准精排与 OOD 拒识、泉质滑动打散与配额分配、半开换水窗口过滤及换水鲜度指数衰减，依托 SQLite WAL 事务台账提供可回溯的策略发布与终排单归档。
- 目标场景：康养旅客按泉质偏好、舒适水温区间、拥挤度容忍与预约时刻检索可用汤池，平台运营人员动态调整精排权重与清池换水排班窗口。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `bather_ctx_in` | 旅客预约偏好解析、时区统一至 UTC、汤池元数据校验与异常记录隔离 | `POST /api/spring/rank` / `CLI rank` | `src/hotspring_pool_rank/bather_ctx_in/context_parser.py` | `tests/test_bather_ctx_in.py` |
| `mineral_welford` | Welford 单趟在线统计与冻结先验特征归一化（零方差保护与批不变性） | `MineralWelfordService` | `src/hotspring_pool_rank/mineral_welford/welford_scaler.py` | `tests/test_mineral_welford.py` |
| `soak_fine_score` | 平移 LogSumExp/Softmax 温度校准、Decimal 概率归一、Helmholtz 自由能 OOD 拒识 | `SoakFineScoreService` | `src/hotspring_pool_rank/soak_fine_score/energy_calibrator.py` | `tests/test_soak_fine_score.py` |
| `spring_div_mix` | Hamilton 最大余额配额分配与滑动窗口同泉质防连屏重排 | `SpringDiversityService` | `src/hotspring_pool_rank/spring_div_mix/hamilton_mixer.py` | `tests/test_spring_div_mix.py` |
| `refill_time_rerank` | `[drain_start, refill_end)` 半开清池窗剔除与指数换水鲜度衰减加权 | `RefillTimeRerankService` | `src/hotspring_pool_rank/refill_time_rerank/freshness_window.py` | `tests/test_refill_time_rerank.py` |
| `spring_cfg_vault` | SQLite WAL `BEGIN IMMEDIATE` 乐观锁策略发布/回滚及 `config_hash` 广播失效 | `POST /api/spring/policy/publish` / `rollback` | `src/hotspring_pool_rank/spring_cfg_vault/policy_registry.py` | `tests/test_spring_cfg_vault.py` |
| `soak_rank_audit` | 绑定 `config_hash` 的终排单归档台账与原子 JSON 导出 | `GET /api/spring/audit` / `CLI audit` | `src/hotspring_pool_rank/soak_rank_audit/slate_archiver.py` | `tests/test_soak_rank_audit.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 极端打分分值（`±500` 量级） | 直接 `exp(x)` 上溢 `inf` 或下溢 `0/0` | 在有效掩码子集上减最大值 `max(x/T)` 后计算 LogSumExp 与 Softmax，并用 `Decimal` 量子化对齐概率和为 `1` | `src/hotspring_pool_rank/soak_fine_score/energy_calibrator.py` | `tests/test_soak_fine_score.py::TestSoakFineScore::test_extreme_logits_plus_minus_500_stay_finite_and_sum_to_decimal_unity` |
| 高基准偏移与全常数泉质特征 | 传统二阶矩公式相减出现负方差或除零崩溃 | 采用 Welford 中心化增量递推，将 `eps` 置于 `sqrt(var + eps)` 根号内，常数特征输出精确 `0.0` | `src/hotspring_pool_rank/mineral_welford/welford_scaler.py` | `tests/test_mineral_welford.py::TestMineralWelfordScaler::test_large_constant_offset_avoids_catastrophic_cancellation` |
| 非温泉域外查询与高置信误放行 | 未校准 Softmax 对滑雪/电玩查询仍输出高置信汤池 | 结合领域意图分与 Helmholtz 自由能 `E(x)=-T*logsumexp(logits/T)` 门限执行显式拒识 | `src/hotspring_pool_rank/soak_fine_score/service.py` | `tests/test_soak_fine_score.py::TestSoakFineScore::test_helmholtz_energy_rejects_non_spa_ood_query` |
| 变长填充拼批与单条推理偏差 | 填充项参与统计导致同请求在单条与多条批中分值漂移 | 推理态锁定先验统计量且在极大值归约前屏蔽 `valid_mask=False` 位置 | `src/hotspring_pool_rank/soak_fine_score/service.py` | `tests/test_soak_fine_score.py::TestSoakFineScore::test_batch_invariance_between_single_and_padded_batch` |
| 泉质配额整数化尾差与同质连屏 | 各泉质比例独立四舍五入后总槽位不等且高分硫泉连续霸屏 | Hamilton 最大余额法保证总槽位精确守恒，滑动窗口交错挑选避免相邻同泉质 | `src/hotspring_pool_rank/spring_div_mix/hamilton_mixer.py` | `tests/test_spring_div_mix.py::TestSpringDiversityMix::test_hamilton_largest_remainder_conserves_exact_target_slots` |
| 清池换水窗口端点归属与时区混用 | 端点时刻重复剔除或放行正在放水的汤池 | 全链路先归算为 UTC，严格按半开区间 `[drain_start, refill_end)` 判定关闭状态 | `src/hotspring_pool_rank/refill_time_rerank/freshness_window.py` | `tests/test_refill_time_rerank.py::TestRefillTimeRerank::test_half_open_drain_window_excludes_start_and_includes_end` |
| 策略并发发布与陈旧缓存复用 | 过期版本号覆盖新策略，或改权重后下游仍读旧缓存 | WAL `BEGIN IMMEDIATE` 校验 `expected_version`，变更后同步更新 `config_hash` 并清空下游三阶段缓存 | `src/hotspring_pool_rank/core/spring_wal_store.py` | `tests/test_spring_cfg_vault.py::TestSpringConfigVault::test_publish_and_rollback_propagate_config_hash_to_registered_stages` |

## 4. 核心一致性与工程不变式
- **模块有向无环图（DAG）**：所有跨模块调用仅经由公开 `contracts` 与 `service` 门面完成；顶层编排器 `HotspringRankingEngine` 串联七个独立子包，无反向引用或循环依赖。
- **概率归一与配额守恒**：有效候选池校准概率经 `Decimal` 量化并由最高分位点吸收尾差，保证精确和为 `1.00000000`；Hamilton 配额分配保证各泉质配额之和严格等于 `target_slots`。
- **版本单调与配置指纹一致**：`spring_cfg_vault` 每次发布或回滚均在事务内更新 `spring_policy_head` 并广播新 `config_hash` 至 `soak_fine_score`、`refill_time_rerank` 与 `soak_rank_audit`，终排单归档拒绝任何与当前生效版本不一致的阶段产物。
- **落盘降级与原子导出**：不可写路径自动退化为内存模式并标注 `FALLBACK_MEMORY` 状态；审计导出采用同目录临时文件写入、`fsync` 落盘与 `os.replace` 原子切换。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线运行，不依赖外网模型权重、远程特征库或第三方运行时包。
- 当前默认内置 `sulfur`、`bicarbonate`、`radon`、`saline` 四类泉质目录及相应热力学舒适度拟合参数，扩展新泉质类型可通过策略发布接口注入配置。
