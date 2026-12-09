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
