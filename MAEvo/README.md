# MAEvo

一个独立的 Python 3.11+ 多智能体自改实验项目。首个任务是从带噪声的事件日志中筛选、归一化、去重并排序用户 ID。固定的外部程序对最终 ID 列表和数量做精确评分。项目没有导入或调用 dsh_complex、DualEvo。

## 先看一次真实运行

- [Qwen3.5-9B 两轮演化报告](runs/qwen-rsi/REPORT.md) · [采纳与拒绝记录](runs/qwen-rsi/history.jsonl) · [冻结团队](runs/qwen-rsi/frozen.json)
- [第二轮父团队的实际自改轨迹](runs/qwen-rsi/traces/g02-review.jsonl) 可以核验第一轮的子代 ID 是否成为下一轮的父代。
- [另一次成本实验](runs/qwen-cost/REPORT.md) 第一轮 Meta 超时，第二轮合并了两个角色。 [较大的一次小样本试跑](runs/qwen-9b/REPORT.md) 没有采纳新版本。实验之间调整过提示词与容错策略，不能合并统计。
- [离线回归报告](runs/local-full/REPORT.md) 使用预定义操作和规则型 Agent，验证训练、投递、版本切换与回退。离线成绩不能当作模型能力结果。

- [Qwen 文件交接轨迹](runs/qwen-projection/traces/solve.jsonl) · [交接单题结果](runs/qwen-projection/answer.json) 验证 audit 与 counter 读取各自的产物。

以上链接对应本机已经生成的运行目录。默认忽略 runs/，重新运行会写入新的目录。

## 本地启动

在项目根目录运行。离线模式只依赖标准库。

```bash
python3 -m unittest discover -v
python3 -m maevo --out runs/demo
python3 -m maevo.report runs/demo
python3 -m maevo --team runs/demo/frozen.json --task examples/task.json
```

输出目录必须尚不存在。省略 --out 自动生成时间戳。默认训练 20 题、选择 20 题、留出 40 题、5 轮，随机种子 42。--jobs 控制同时评估的独立题数，单题内部按拓扑序串行执行，节点上下文、文件授权和整题预算各自隔离。

## 复现 Qwen 小规模闭环

使用带 OpenAI SDK 的 Python，本机验证过 /opt/anaconda3/bin/python3。新环境可执行 `python3 -m pip install -e '.[openai]'`。模型服务如果只监听远端回环地址，先在单独终端建立本地 SSH 转发，保持该终端运行。把环境变量 MAEVO_HOST 设为有权限的 SSH 目标，例如 user@host。

```bash
ssh -i ~/.ssh/id_rsa -o ExitOnForwardFailure=yes -N \
  -L 127.0.0.1:42891:127.0.0.1:28000 "$MAEVO_HOST"
```

再在项目目录运行。示例中的 unused 仅用于当前无需 API 密钥的转发地址，其他服务按其实际鉴权方式配置。不要将密钥写入团队配置。

```bash
export OPENAI_BASE_URL=http://127.0.0.1:42891/v1
export OPENAI_API_KEY=unused
/opt/anaconda3/bin/python3 -m maevo --backend openai --model Qwen/Qwen3.5-9B \
  --rounds 2 --train 2 --selection 2 --test 2 --jobs 2 --out runs/my-qwen
```

复用已冻结的团队和新的输入。将 --team 改成 examples/team.json 可查看显式文件交接示例。

```bash
/opt/anaconda3/bin/python3 -m maevo --backend openai --model Qwen/Qwen3.5-9B \
  --team runs/my-qwen/frozen.json --task examples/task.json
```

完成后在转发终端按 Ctrl+C。Qwen3.5 使用兼容网关的 JSON 模式和关闭思考选项。其他 OpenAI 兼容模型需能稳定遵循 JSON 协议。可选 Anthropic 适配器需要单独安装对应 SDK，此次没有验证其完整运行。

## 一轮如何工作

1. Root 读取任务说明和两个无答案训练样例，生成 1–4 个 Worker 的团队。Root 在图外，独立提交最终结果。空图用于 Root 对照。
2. 控制器展开默认边、拒绝环和非法角色，按直接前驱构造每个节点的可见输入。每题创建全新的 Runtime。
3. Meta 只得到训练题证据、通过标记、状态与近期摘要。全对时只寻求更低的成本。所有诊断均为待验证假设。
4. 父团队沿自己的 DAG 传递改进建议，控制器在自改期间将文件边临时投影成 summary 边。Root 依据出口建议生成候选配置。它没有修改评测器或代码的接口。
5. 在同一选择集和预算上重新运行父子版本。检查修改是否实际执行。优先通过题数，同分时选总 token 更少的一方。未采纳候选也保留。没有统计显著性门槛，2 个 token 的微小差异也能触发采纳。
6. 迭代结束后冻结团队，分别评测 Root、初代和冻结版。训练、选择和测试使用不同的合成数据，仍来自同一任务模板。留出结果不参与该次运行的改图。多次调试使用同一随机种子，正式研究应重新划分数据并更换种子。

## 模块与接口

| 文件 | 实现 |
|---|---|
| [dag.py](maevo/dag.py) | DAG 规范化、拓扑校验、选择性投递、缺失依赖传播 |
| [agent.py](maevo/agent.py) | 工具循环、输出检查、错误恢复、状态与事件 |
| [context.py](maevo/context.py) | 按完整交互裁剪、保护任务与输入、整题预算与 Root 预留 |
| [artifacts.py](maevo/artifacts.py) · [tools.py](maevo/tools.py) | 不可变 JSON 快照、清单、读取授权、确定性表格投影 |
| [backends.py](maevo/backends.py) · [local.py](maevo/local.py) | 模型提示与远程调用、可复现的离线操作语法 |
| [bench.py](maevo/bench.py) | 合成数据与外部评分 |
| [evolve.py](maevo/evolve.py) | 生成、诊断、自改、实际生效检查、配对选择与版本归档 |
| [report.py](maevo/report.py) | 离线检查版本链、用量和冻结结果，生成 Markdown |

### 边与文件

简写边 `["a","b"]` 仅传 summary，完整示例见 [team.json](examples/team.json)。显式边的 fields、intermediate、final 各自选择可见字段与文件引用。required 为假时允许缺失。allow_partial 为真时只能选择已核验的消息与中间产物。没有授权的文件读取会返回错误。引用权限不沿图自动传递，模型也不能执行任意 Shell。

[单题示例](examples/task.json) 额外定义了两个只读表格视图。project 工具按列筛选原始记录，确定性生成异常行和原始 ID 列。audit 仅获得异常行文件，counter 仅获得原始 ID 文件。所有节点仍能看到原始任务。通用 publish 只保证 JSON 类型、权限和完整性，不能证明内容正确。用真实数据前应按领域增加内容校验。

### 错误与留档

- 单次尝试最多 8 轮，工具上限 12，节点默认时限 90 秒。网关瞬时错误最多重试两次，非瞬时服务故障中止实验。输出结构错误允许修正一次。连续无进展且没有部分产物的节点最多用新会话重跑一次。所有重试共用总预算。
- 窗口估算按保守的 UTF-8 字节额度裁剪旧工具对，必要输入过长会明确失败。模型实际用量优先使用服务端记录。离线后端按文本长度估算。
- 必要输入缺失会跳过后继，独立分支继续。出口不完整时不能按完整成功计分。模型提出的修改说明也可能不准确，应以配置差异和运行轨迹为准。
- 每轮目录保留 settings.json、teams/、current.json、history.jsonl、evaluations.jsonl、traces/、artifacts/、usage.jsonl、frozen.json、report.json、REPORT.md。单题模式写入 answer.json。记录里含原始任务、模型公开输出和工具交接，当前仅用于合成数据，勿提交私有数据或密钥。
- 第一版的公开任务格式及最终输出校验针对日志去重。扩展任务时需要同时替换数据生成、交付契约、Root 提示和独立评分器。初代模型提示优先生成短消息边，显式文件边可在单题模式载入。离线后端只执行自己的操作语法。

设计借鉴 [Raven](https://arxiv.org/abs/2609.33439) 的独立 Host 与 DAG、[ASGM](https://arxiv.org/abs/2612.12732) 的父团队自改。当前只演化团队配置，不自改评分器、底层模型或执行代码。
