# DualEvo 模型请求重试 V1

## 范围

Python 的统一入口是 `dual_evo/model_retry.py`，用于提案、规划和模型评分。Node 的统一入口是 `dsh_complex/modules/model_retry.mjs`，用于归纳、模型检索和执行转发。两端使用相同的重试规则。仅在新实验副本启用，不覆盖已运行的代码、进程、评分记录或 H₀。

| 条件 | 行为 |
| --- | --- |
| HTTP 408、429、500、502、503、504，暂时性网络超时、连接重置等 | 首次请求后最多重试 3 次。重试前随机等待 2–4 秒、4–8 秒、8–16 秒 |
| 有效的 Retry-After | 按较长的等待时间执行。超过 60 秒或没有足够的任务剩余时间则停止 |
| 401、403 等确定性错误 | 立即停止。已有的接口或参数兼容回退共用同一请求次数上限 |
| 下游断开或执行流已经开始转发 | 停止转发，不重新拼接或重放 |
| 执行转发重试耗尽 | 已识别的上游故障保留在 infrastructure-errors，抛出 RequestFailed，避免外层重复执行工具或重跑整题 |
| 视觉评分中断 | 已完成的独立投票保留在工作目录。再次评分时复用相同提交已完成的投票 |

环境变量 `DUALEVO_MODEL_RETRIES` 可设为 0 到 3，默认 3。设为 0 可关闭额外尝试，包括参数回退。设置 `SAB_DEADLINE` 时采用 Unix 秒，执行转发使用对应的毫秒请求头。等待和每次请求的超时受剩余时间约束，读超时不等于完整响应的硬性时间限制。

重试事件为 `model_retry` 和 `model_exhausted`。Python 和 Node 输出结构化日志，执行转发使用 `SAB_WIRE_LOG`。同一逻辑请求复用 X-Request-ID，单次尝试用 X-Attempt-ID 区分，从 0 开始计数。日志不记录请求正文、认证值或模型输出。请求标识用于追踪，无法保证上游在断连前没有执行或计费。上限约束客户端发往下一跳的次数，Copilot API 的内部重试应独立核对。

## 在独立实验中使用

1. 在新目录准备配套的 `source/DualEvo` 和 `source/dsh_complex`，按原项目安装依赖。运行中的实验继续使用其已固定的源码和配置。
2. 对已有 GPT Responses 或 Qwen Chat 实验适配器的**离线源码副本**，从两个项目的共同父目录运行下面的生成命令。输出必须是新目录。生成器检查已知的转发器和评分模块版本以及必要的源码位置。发现不兼容版本会停止。

```sh
python3 DualEvo/deploy/model_retry_v1/build_adapter.py \
  "$ADAPTER_SNAPSHOT" "$NEW_RUN/adapter" "$PWD/dsh_complex"
```

3. 生成器仅处理顶层 Python、MJS 源文件。它不安装依赖、不复制运行配置和结果、不启动实验。新实验的路径、运行时、路由、配置和密钥需独立配置。启动前检查旧适配器中固有的绝对路径、历史缓存和额外辅助脚本，避免引用活跃实验目录。单独分发评分脚本时，需附带 `dual_evo/model_retry.py` 到脚本同目录，或安装本版 DualEvo。
4. 新适配器设置 `DUALEVO_RETRY_OWNER=relay` 并关闭 DSH 步骤层重试。只更新 Python 源码不会切换旧转发器。绕过适配器直接用原生 DSH 时，执行模型仍使用自身的提供方策略。不要给未接入 V1 转发器的调用手动设置此标记。

## ScienceAgentBench 的 GPT 执行并发

用上面的生成器从原始 GPT 实验适配器构建新目录。将生成的 `runner.py`、`gpt_relay.mjs` 和 `relay_http.mjs` 配套使用。已有实验目录不会自动升级。生成器只给采用 8 个端口、每端口 2 个执行槽的 GPT 主评测设置默认 16 路并发。启动前可以用 `export SAB_GPT_WORKERS=8` 调低，允许范围为 1 到 16。实际并发也受待执行题数和可用槽位限制。Qwen 的调度、提案模型和通用 CLI 的 `--concurrency` 默认值保持原样。

每次执行一题时生成独立会话，同一题内的多轮调用和传输重试沿用同一个 `x-session-id`。上游网关需要按该请求头固定后端。请求保留原有消息 ID 和工具调用配对。转发日志的 `affinity` 字段只保存会话 ID 的哈希前缀。旧版无会话的 GPT 转发路径会被拒绝，回退时也要配套切换执行器和转发器。

本版不引入自动补分、动态并发或断流续写。外部工具执行不走模型重试。

## 离线测试

在两个仓库的共同父目录执行，需安装项目依赖并允许本机回环测试。测试用模拟端点，不调用真实模型。

```sh
export DSH_COMPLEX_REPO="$PWD/dsh_complex"
(cd DualEvo && python3 -m unittest discover -s tests -p test_model_retry.py)
(cd DualEvo && python3 -m unittest discover -s tests -p test_adapter_concurrency.py)
(cd DualEvo && node --test tests/test_relay_v1.mjs)
(cd dsh_complex && node --test test/model_retry.test.mjs)
```
