# RoboDesign · 单机器人能量单元装配（energy_assembly）

独立任务域 `energy_assembly`，不加载双车任务、旧任务轨迹或已进化的 Designer。复用仓库的 `rm_arm` 仿真内核、`energy_rack.py` 和外部 `~/Desktop/Squirtle/cap-x/capx/envs/assets/rmul2026` 资产。单独评测不需要 DualEvo、Node 或模型服务。

## 运行

### 车载相机（structure_v1）

`robot_read catalog` 的 `cameras` 提供物料和模拟参数，安装与读取示例见 [Designer 接口](designer/interface.md)。唯一图像源为固定在机器人刚体上的已购相机。无相机不创建渲染器。多台共享离屏渲染器，逐台输出独立视图；无台数配额，受预算、空间及运行资源限制。无桌面时在启动 Python 前设置 `MUJOCO_GL=egl`。

| 型号 | 尺寸 mm / 质量 | 焦距 / 光圈 | 标称水平×垂直视场 | 模组预算 |
|---|---|---|---|---|
| Raspberry Pi Camera Module 3 (`imx708`) | 25×24×11.5 / 4 g | 4.74 mm / F1.8 | 66°×41° | $25 / ¥175 |
| Raspberry Pi Camera Module 3 Wide (`imx708_wide`) | 25×24×12.4 / 4 g | 2.75 mm / F2.2 | 102°×67° | $35 / ¥245 |

两者均为 Sony IMX708，4608×2592，像元 1.4 μm。参考 [官方规格](https://www.raspberrypi.com/documentation/accessories/camera.html) 和 [发布定价](https://www.raspberrypi.com/news/new-autofocus-camera-modules/)，按项目固定 7 元/美元折算；不是实时报价，不含线缆、接口扩展或计算板。模组以均匀长方体近似，背面中心须落在同一刚体的非相机实体上。安装在机械臂上的相机会随关节运动。

仿真采用 160×90、5 Hz、无畸变针孔投影，像素中心从 0 计数，`fx=fy=45/tan(垂直视场角/2)`，`cx=79.5, cy=44.5`。由垂直视场与画幅推导的水平视场与标称值略有不同。该 K 仅适用于仿真帧，不是实机标定。未模拟自动对焦、近焦模糊、传感器噪声、曝光、滚动快门或传输延迟。控制器收到图像不等于已执行视觉识别或纠偏。

### 六方向根部强度筛查（structure_v1）

`strength.py` 在建立场景时为每个活动刚体寻找唯一包含父关节锚点的金属矩形或实心圆柱。检查截面位于锚点投影到杆中心线处。矩形局部 X 取最长边（同长优先原 X、Y、Z），其余两轴循环排列；圆柱按原 Z、X、Y 排列。每个 2 ms 步在撤销临时外力前统一更新 `cfrc_int`，将父子刚体间的载荷从运动树质心变换到该截面。六项依次为 Mx、My、Mz（N·m）和 Fx、Fy、Fz（N）。任一绝对值达到对应上限即 `structural_overload`，立即终止并清零该槽得分；不是多项求和，也不表示实物已经断裂。

暂定铝/钢屈服强度 240/235 MPa、弹性模量 70/200 GPa，安全系数 2。弯曲按弹性截面模量，剪切许用应力取许用正应力除以 √3，矩形扭转采用保守系数 0.208。轴向正负均按屈服与弱轴欧拉临界力较小者限制，假设悬臂有效长度为截面至远端距离的两倍，拉伸可能偏保守。

`validation.strength` 保存阈值、分量绝对峰值、最大利用率时刻的有符号载荷及未覆盖零件 `unchecked`。不将刚体合力复制给每个零件；多件共用锚点、非根部、球体、底盘和橡胶不单独判强度。闭环只检查树关节处传递的载荷。此筛查不覆盖连接件、孔边应力集中、组合应力、疲劳和挠度，不能替代实物验证。

### 电机与仿真路径

`structure_v1` 的关节和车轮使用输出轴转矩–转速近似模型。每个物理步按真实转速限扭：额定转速以内可用额定转矩，超过后同向转矩上限线性降至空载转速处的零，反向制动仍受额定转矩限制。不强改关节速度，不因瞬时超过额定转速判负。目录 `no_load_rpm` 为待核实的仿真假设；未模拟热保护、峰值过载或机械破坏。`validation.motors` 记录绝对峰值转速、超额定累计秒数和限扭累计秒数。旧硬阈值成绩须复测后比较。

**双路径**：旧七参数基线的腕轴和手指仍无传动，只支持静态检查。正式 Designer 可通过 `robot_edit` 切换到方案 A 的 `structure_v1`，由 `structure.py` 编译、`structural_trial.py` 在 EnergyRack 中运行和验收。新接口、坐标、控制周期及最小语法示例见 [designer/interface.md](designer/interface.md)。历史理想驱动成绩不适用于新路径。尚未证明新设计可完成六槽装配。

从仓库根目录运行。当前验证环境为 Python 3.10、MuJoCo 3.5、NumPy 1.26、OpenCV 4.12、SciPy 1.15、trimesh 4.11、Pillow 12.1、EGL。评分默认开两个独立仿真进程；显存不足设 `RM_WORKERS=1`。

```bash
export PYTHON="$HOME/Desktop/Squirtle/cap-x/.venv/bin/python"
"$PYTHON" -m RoboDesign.energy_assembly.evaluate --expert --report /tmp/rm-expert.json
"$PYTHON" -m RoboDesign.energy_assembly.evaluate --report /tmp/rm-initial.json
```

第二条评估未优化初始设计，失败返回 1 并保留报告。它不是 H₀：H₀ 是有多轮试验权限的初始 Designer。

自进化另需 Node 22、已安装依赖的 `dsh_complex` 和本地 4141 Astra 模型代理。会使用上游模型额度。默认一轮、一个提案；可追加 `--rounds 3 --proposals-per-round 2`。每次使用新输出目录。

```bash
bash RoboDesign/energy_assembly/run_astra.sh
```

输出在 `experiments/energy_assembly/astra_时间戳/`。`dualevo_report.json` 的 `final_revision` 是入选 Designer 摘要，不是机器人 ID。`trajectories/*pareto*.jsonl` 中按 `bundle_digest` 匹配，`robot_artifacts` 指向该次冻结方案。`state.json` 记录调试历史，`submission.json` 是机器人，`grade.json` 是逐槽筛选结果。只在选定设计后使用额外噪声种子复测：

```bash
"$PYTHON" -m RoboDesign.energy_assembly.evaluate --submission /path/to/submission.json --report /tmp/rm-holdout.json
```

## 协议

- 外层仅更新 `designer/h0` 对应的八类 DSH 资源。内层每次从 `designer/initial.json` 新建工作区；`robot_read/edit/workspace/test/submit` 仅经桥接协议访问。脚本按任务保存在 `robot/state.json` 的 files 字典，控制源码在 edit 时复制进设计，随提交冻结。不会自动跨代继承脚本。开发与筛选都不给 Designer 传入评分种子。
- 训练任务覆盖 0、2、5 号槽，筛选要求同一冻结方案通过全部六槽，每次设计最多三次调试。每槽重建场景，单独向同一个装配槽转移一个能量单元，不是连续装六个。`designer/holdout.json` 不传给 DualEvo，额外复测只改变噪声种子，不代表未知场地泛化。
- 收纳、伸展、干涉及模拟传感器规则见 `designer/interface.md` 和 `rm_arm/README.md`。至少一种伸展模式须覆盖全部槽位。违反尺寸、干涉、底盘倾斜或轮速限制、初始逆解不可用时无有效公共模式，整组得零分。其余按 `0.9 × 完整成功率 + 0.1 × 平均阶段分/100` 评分。阶段分代表已进入的动作，不等同于最终验收。全槽成功才算通过。沿用 DualEvo 的同分低成本优先规则。
- 硬件预算 7100 元。电机、传感器按本地目录，美元固定折算 7 元，连杆按 100 元/米估算。固定车架、相机等不计入，不能当作采购总价。
- 旧基线仍可复测。新路径允许拓扑、夹爪、轮组、传感器和控制器设计；被动铰链和导轨为理想关节，传感器为测量点，不自动生成轴承、导轨或传感器壳体。设计者需建支架。仿真通过不代表实机、制造公差或强度已验证。
- Linux 需要 `libseccomp.so.2`。`worker.py` 在独立解释器中先设置资源限制和系统调用白名单，再编译/执行源码；初始化失败不回退宿主执行。只通过管道收发 JSON，无共享可写目录；不支持 NumPy、任意导入或直接访问 MuJoCo。隔离限于脚本子进程，不是整个 DSH 的虚拟机。
- 新路径在收纳态预检、实际运动逐步检查，不使用固定六轴的插值展开轨迹。结构阶段分为双垫接触 20、脱离 35、持物到站 65、装入 75、释放 90、撤离并稳定 1 秒 100。物理步 2 ms，控制步 10 ms，每槽最多 60 仿真秒，另有 60 秒墙钟上限。仅用新路径内结果比较。

## 官方机械验收

`official_validator.py` 由环境调用，不是 Designer 工具。`robot_test`、`robot_read results` 与评分摘要只返回机械验收状态、任务成功与分数等公开字段。研究者可在 `state.json` 和 `grade.json` 查看 `validation`。这是现有工具白名单下的接口隔离，不是操作系统级文件隔离，不能直接给 Designer 开放宿主文件访问。

折叠静态验收分别检查尺寸、实体穿插（超过 0.1 mm）、不同电机总成间隙（至少 1 mm）、与甲板的接触连通性、同轴直驱链与静止重力矩。连通不证明紧固或强度。直驱需要对应的铰链、父件电机、法兰、联轴件与子件；未支持的传动（含齿轮齿条）不放行。通过后按控制器的展开目标逐段插值，最大关节采样间隔 1°，复查几何和空载静态力矩，再进入逐物理步的任务检查。未采样路径、瞬间碰撞、负载动态裕度和实物可制造性不在此保证内。静态 CAD 只能做几何审查。

从仓库根目录复测已有 H0 和 concept_01（不使用模型服务，不覆盖旧成绩）：

```bash
"$PYTHON" -m experiments.energy_assembly.audit_examples
```

## 测试

```bash
cd DualEvo
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ROBODESIGN_E2E=1 "$PYTHON" -m pytest -q tests/test_energy_assembly.py tests/test_official_validator.py
```
