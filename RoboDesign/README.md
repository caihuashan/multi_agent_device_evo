# RoboDesign

DualEvo 进化 Designer 的设计方法。任务定义、物理仿真与评分归 RoboDesign；DSH 负责执行 Designer。每个任务独立选择起始 Designer、训练样本和筛选集，不默认进行联合进化或跨任务迁移。

| 任务域 | 物理系统 | 实验输出（相对仓库根目录） |
| --- | --- | --- |
| [cooperative_transport](cooperative_transport/README.md) | 双车协同搬运包裹 | `experiments/cooperative_transport/` |
| [energy_assembly](energy_assembly/README.md) | 单台移动操作机器人抓取和装配能量单元 | `experiments/energy_assembly/` |

`shared/` 提供模型启动参数、Designer 工作区锁和原子写入协议。硬件目录、结构约束和评分规则由各任务独立维护。单机任务的仿真内核和能量架分别在 `energy_assembly/rm_arm/`、`energy_assembly/energy_rack.py`。

## 当前实验：仅运行单机任务

从仓库根目录执行。启动自进化会调用本机模型代理，单独评测不调用模型。

```bash
export PYTHON="$HOME/Desktop/Squirtle/cap-x/.venv/bin/python"
bash RoboDesign/energy_assembly/run_astra.sh
```

旧路径 `PhysicalMARSI`、`PhysicalMARSI_RM`、`rm_arm`、`energy_rack.py` 及各任务的 `runs` 是兼容链接，不是另一份源码或实验记录。旧的冻结机器人可直接用 `python -m RoboDesign.energy_assembly.evaluate --submission 文件 --report 输出文件` 复测。旧单机 Designer 使用 `marsi_*` 工具；如需按旧协议继续实验，同时传入旧运行的 `--dsh-tasks .../physical_tasks.json` 和 `--seed-bundle .../candidates/版本`。新单机任务使用 `robot_*` 工具。
