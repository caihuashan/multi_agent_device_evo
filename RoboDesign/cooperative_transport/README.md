# RoboDesign · 双车协作搬运（cooperative_transport）

这是独立的 MuJoCo 实验，沿用 `multi_agent` 的任务尺寸、轮组、动作周期与停稳规则，不覆盖原项目。可以单独运行 RGB 基线，也可由 DualEvo 进化负责设计的 Agent。单价、物理参数与评分程序不开放编辑。采用刚体接触和瞬时超载判定，不含弹簧或有限元，未做实机标定。

## 双层 RSI 实验

外层 DualEvo 只更新 [H0](designer/h0) 的八类原生资源：prompt、memory、skill、tool、workflow、hooks、subagents、policy。内层设计从空硬件、空检测配置和不发送消息、不驱动的接口模板开始。首次编辑必须提供完整双车硬件。`examples/example.json` 仅供独立仿真使用，不作为 Agent 起点。

Designer 用 `marsi_read` 查看规格、零件目录、当前方案和实验结果，用 `marsi_edit` 更新硬件、检测参数或三个程序，用 `marsi_test` 试跑，最后用 `marsi_submit` 冻结一个方案。参见[工具与程序接口](designer/interface.md)。新方案使用 `python-v1`，旧版标量程序仅用于回放。初始源码位于 `designer/initial/`，运行时编辑的是每个任务独立的源码副本，最终随硬件保存在 `submission.json`。

| 设备 | 每 50 ms 调用一次 | 返回值 |
|---|---|---|
| [相机](designer/initial/camera.py) | `step(rgb, time_s)`，直接接收 RGB，可用 NumPy、OpenCV 重写全部视觉算法 | 四个自定义数值，或 `None` 不发送 |
| [车 A](designer/initial/car_a.py)、[车 B](designer/initial/car_b.py) | `step(time_s, message, age_s, force_n)`，消息失效时消息与年龄为 `None`，无传感器时力为 `None` | 左、右轮速度，外部限幅至 −4～+4 rad/s |

每个设备使用独立 CPython 子进程，支持函数、类、循环和跨帧状态，每个包裹重新初始化。相机不再由宿主预先识别目标；`silent_frames` 只统计未发送消息的帧数，不代表识别失败。延迟、丢包、传感器采样、计价和评分由宿主控制。

运行需要 Linux、`libseccomp.so.2` 和可用的 seccomp 过滤器，不可用时拒绝运行，不回退到宿主执行。子进程使用干净环境和预加载模块；提交程序不允许打开文件、创建网络连接或新进程。相机/每辆车的额外虚拟地址空间分别为 384/8 MiB，单次回包超时 500/50 ms，单样本 CPU 上限 90/8 秒。这些是仿真保护预算，不代表麦昆实机性能或实时保证。处理不可信代码时仍建议在专用隔离环境运行整个实验。

[任务清单](designer/tasks.json) 有三个训练任务，各可试跑两次。筛选任务预算 1200 元，可试跑三次，冻结后测扁平袋、松散袋、偏心袋和纸箱。每级每种货物 3 场，共 36 场。筛选集不能当独立泛化集。`MARSI_GRADE_WORKERS` 控制并发场数，默认 1。

样本为 `[profile, seed, level]`。每场按种子独立抽取 60–150 g 均匀随机质量（含配重，保留 0.001 g），同一种子可复现，记录在 `report.json` 的 `setup` 中。通信使用各场种子。两车无身份标记，不提供图像与控制器的对应关系。L1 对齐直推，随机分配两车左右位置；L2 货物横移 ±20 mm、偏航 ±8°，车心在后方共用 10×10 cm 区域内、偏航 ±45°；L3 货物横移 ±20 mm、偏航 ±15°，车心在后方共用 20×20 cm 区域内、偏航 [0°,360°)。拒绝两车最大外廓重叠的样本。正负轮速允许前进、倒车与原地旋转。

### 启动

**本机 GPT-6.3 Astra**：安装下述 Python 和 Node 依赖后，在仓库根目录、已激活 MuJoCo 虚拟环境的情况下执行：

```bash
bash RoboDesign/cooperative_transport/run_astra.sh
```

从旧运行的入选 Harness 热启动时追加 `--seed-bundle /绝对路径/旧运行/candidates/入选版本 --rounds 5 --proposals-per-round 3 --timeout 2400`。新实验的 `candidates/H0` 始终指本次起点，原版本见 `dualevo_report.json` 的 `seed_source` 与 `seed`。不继承旧评分或轨迹库。设置 `MARSI_GZIP_CONTACTS=1` 可将原始接触日志无损压缩为 `contacts.csv.gz`。

执行者、提案者、摘要模型都使用 `http://127.0.0.1:4141/v1/responses` 上的 `gpt-6.3-astra`。本机代理无需客户端密钥时使用占位值；如代理要求认证，通过 `MARSI_ASTRA_KEY` 传入。`PYTHON` 可指定虚拟环境的解释器路径。脚本默认运行一轮、一个提案，输出到 `experiments/cooperative_transport/astra_时间戳/`。可追加 `--rounds 2 --proposals-per-round 2` 等 CLI 参数。真实实验会消耗代理上游模型额度，访问本机代理不代表离线推理。

**其他模型（vLLM 示例）**

从仓库根目录执行，使用同一 Python 环境和 Node.js（已测试 Node 22）。示例假定已在本机 8000 端口部署支持流式工具调用的模型；按实际服务调整 executor patch 和 proposer 参数。摘要模型默认跟随 proposer，也可设置 `DSH_SUMMARY_BASE_URL`、`DSH_SUMMARY_MODEL` 和对应密钥。每次实验用新输出目录。

```bash
python -m pip install -r RoboDesign/cooperative_transport/requirements.txt
(cd dsh_complex && npm ci --ignore-scripts)
cd DualEvo
export DSH_SUMMARY_API=chat/completions
python -m dual_evo evolve-dsh --dsh-repo ../dsh_complex \
  --dsh-tasks ../RoboDesign/cooperative_transport/designer/tasks.json \
  --executor-patch ../dsh_complex/examples/patches/vllm_qwen35_4b_nothink.json \
  --proposer-base-url http://127.0.0.1:8000/v1 --proposer-model Qwen/Qwen3.5-4B \
  --proposer-expert-prior ../RoboDesign/cooperative_transport/designer/prior.txt \
  --no-pareto-feedback --proposer-web-search none --evolution-wiki \
  --rounds 2 --proposals-per-round 1 --timeout 900 --output-dir ../experiments/cooperative_transport/dualevo01
```

无需真实模型的联调：在 `DualEvo/` 下运行 `MARSI_E2E=1 DSH_COMPLEX_REPO=../dsh_complex python -m pytest tests/test_dsh_backend.py -k physical`。测试需要 pytest、本地回环网络和可用的 MuJoCo 渲染环境。模型回复由脚本生成，仿真和筛选真实执行。

### 查看与回放

`dualevo_report.json` 记录入选版本，`candidates/` 保存 Harness，`stream_memory/` 保存进化经验。`robots/<run_id>/` 下的 `state.json`、`submission.json`、`test_*`、`grade_*` 和 `grade.json` 分别对应设计状态、冻结方案、试跑、评分样本和评分汇总。回放时从 `physical_tasks.json` 选对应的 profile 和 seed；示例为 `train-light` 的第一个评分样本。从 `RoboDesign/cooperative_transport/` 执行，替换实际运行 ID：

```bash
python experiment.py --submission 'runs/dualevo01/robots/<run_id>/submission.json' \
  --profile flat --parcel-seed 201 --render-scale 1 --out runs/replay01
```

回放指定质量时需追加 `--mass-g`，例如袋子 `--profile flat --parcel-seed 411 --mass-g 60`，纸箱 `--packaging carton --seed 422 --mass-g 150`。回放应使用相同的渲染后端和运行环境。`--suite holdout` 可以额外检查冻结方案在保留样本上的表现，不用于调参。

## 目录

- `experiment.py`：命令行入口、通信队列、仿真循环、接触记录与评分。
- `marsi/`：`design.py` 校验装配并计费，`parcels.py` 采样包裹，`scene.py` 生成场景，`baseline.py` 实现相机识别与两车控制。
- `config/`、`examples/`：硬件目录与可供 Agent 修改的设计示例。
- `assets/`、`tools/`：仿真贴图及包装纹理生成脚本。`runs/` 链接至仓库根目录下的 `experiments/cooperative_transport/`，只存本地结果，不提交。

## 运行

Linux，Python 3.10，默认 EGL，可通过 `MUJOCO_GL` 改后端。建议在新虚拟环境安装 `python -m pip install -r requirements.txt`。本机验证环境为 MuJoCo 3.5.0、NumPy 1.26.4、OpenCV 4.12.0；新装环境固定兼容 NumPy 1.x 的 OpenCV 4.11。

```bash
cd RoboDesign/cooperative_transport
python experiment.py --out runs/first
python experiment.py --packaging mailer --out runs/bag01
python experiment.py --packaging mailer --render-scale 4 --out runs/bag_detail
python experiment.py --design examples/mixed.json --task cylinder --camera pi2 --out runs/cylinder01
```

每次必须用新目录。`--task box|offset|cylinder|corridor`，固定包装为 100 g；`--camera pi2|pi3|pi3_wide` 可覆盖设计文件。默认通信随机种子 42、下行延迟 100 ms、独立丢包率 0.05；可改 `--seed`、`--delay-ms`、`--loss`。250 ms 过期，车端停转。60 s 内货物到 (0.25,0) m，中心误差 ≤30 mm、速度 <10 mm/s、偏航 ≤10°（圆柱豁免），连续 21 个控制采样点通过。倾倒超过 60° 失败。

## 快递包装

`--packaging carton`（默认）为牛皮纸箱、封箱胶带和模拟面单；`--packaging mailer` 为深灰塑料快递袋、热封边、褶皱和模拟面单。两张纹理由 `python tools/packaging.py` 离线生成，已随仓库提供，不是实拍。面单不编码任务信息。相机基线从同一幅 RGB 图像提取牛皮纸和冷灰色区域，不接收包装类别，也不解码面单。

只指定 `--packaging mailer` 时保留固定基准：非圆柱任务采用弧面视觉网格（中心约 40 mm，封边约 2 mm）和原长方体碰撞体，薄边附近可能提前接触。圆柱仍是圆柱。使用下方的 `--profile` 或 `--suite` 才启用不同的刚性凸包碰撞体。

`--render-scale 1|2|4` 同时调整相机 RGB 输入和保存图片的宽、高，不改变视场。默认 2，复现旧分辨率用 1，查看细节可用 4。倍数和实际分辨率记录在 `report.json` 的 `render_scale`、`render_px`。4 倍时像素数为基础值的 16 倍，渲染和视觉处理更慢；比较不同设计时应固定倍数。

## RSI 包裹评测

```bash
python experiment.py --profile offcenter --parcel-seed 1003 --render-scale 1 --out runs/replay01
python experiment.py --suite train --render-scale 1 --out runs/train01
python experiment.py --suite holdout --render-scale 1 --out runs/holdout01
```

`--profile` 和 `--suite` 自动选择塑料袋，支持 `box`、`corridor`、`offset`，不接受 `carton` 或 `cylinder`。单次 `--parcel-seed` 默认为 42；只传种子时改变标准袋外观，不改变标准碰撞体。套件固定每种袋型一个样本，不能用 `--parcel-seed` 覆盖。通信 `--seed` 独立，按控制帧和车抽样，视觉丢帧不改变后续丢包时序。

| 袋型 | 名义中心厚度 mm | 变化 | train / holdout 种子 |
| --- | --- | --- | --- |
| `flat` | 22–30 | 薄袋 | 1000 / 9000 |
| `packed` | 34–46 | 较方正，顶部较平 | 1001 / 9001 |
| `puffy` | 48–60 | 鼓起的弧面 | 1002 / 9002 |
| `offcenter` | 34–46 | 内件沿长轴偏移 12–22 mm | 1003 / 9003 |
| `loose` | 28–42 | 边缘扰动较大、褶皱较深 | 1004 / 9004 |

参数为实验假设，不是实物统计。名义宽 90–112 mm，长 184–216 mm（通道上限 204 mm，偏载任务 264–296 mm），封边 1–3 mm，质量 85–115 g。视觉网格每面 129×65 点，低频扰动控制收边，面单随种子移动。每隔 4 个网格间距取样，用上下表面共 1122 点构造刚性凸包；不能表示局部凹陷或软袋变形。70% 质量分配给凸包，30% 给不可见配重，`content_offset_mm` 作用于袋身隆起位置和配重，不等于质心偏移。`offset` 任务另外给配重沿长轴加 90 mm 偏置。保留原接触力记录与摩擦参数。

非标准袋的 `report.json` 用 `collision: convex_hull_four_point_floor` 区分旧版 `convex_hull`。凸包只与车辆、推板和墙等普通几何体接触，避免袋底凸包在平面上切换支撑点引起自发漂移。地面由四个不可见、零质量、半径 3 mm 的球形接触点支撑，球心横纵坐标分别为名义宽、长的 ±20%，底端与名义袋底齐平，滑动摩擦系数仍为 0.3。碰撞位 1、2、4 分别用于普通几何体、地面和袋身凸包；支撑点仅接受地面。该近似改变支撑范围与摩擦力矩，不是实物标定。标准袋、纸箱和圆柱仍使用原碰撞体。比较历史方案时应使用同一接触模型复测。

套件先写 `manifest.json` 冻结参数，每种袋型独立保存原始日志和 `report.json`（含 `parcel`、`collision`），完整结束后写 `summary.json`。对比候选设计时，固定任务、套件、渲染倍数及通信参数，分别最大化 `success_rate`、最小化 `total_cny`，成本按单套硬件计算。单例复现时使用相同设计、任务、通信和渲染设置，以及对应的袋型和种子。

设计 JSON 不能覆盖包裹和评分。由评测端指定命令行，不把生成参数传给控制器；这是接口分离，不是进程沙箱。`train` 用于迭代，`holdout` 只用于定稿复核，不反馈给搜索。种子在本地可见，五例仅用于快速对比，不代表真实成功率。正式盲测应在独立评测端使用更多未公开种子。

## 给设计 Agent 的输入约定

- `config/catalog.json` 是零件及价格表。`marsi.design.compile_design(design)` 返回相机、两车装配、分项成本和增重；无需启动仿真。双车 `cars[0]` 为 A、`cars[1]` 为 B。每车 1–16 个 `parts`，组合方式不预设平板或 V 板；示例 `examples/mixed.json` 使用全部四种材料。
- `center_mm=[前向,左向,高度]` 以初始轮轴中心在地面的投影为原点，`yaw_deg` 绕竖直轴逆时针，默认 0。局部 +X 是板正面，+Y 是板的跨度方向。`size_mm=[厚度,跨度,高度]` 用全尺寸，单位 mm，不是 MuJoCo 半尺寸。PLA 为实心长方体；FR-4、CFRP 为矩形库存板，厚度 1/2/3 mm；6061-T6 管用 `stock`（外径×壁厚，如 `6x0.5`）及 `length_mm`，沿局部 Y 轴。管按空心算质量，外圆柱近似碰撞和惯量，不模拟管内接触。
- 组装包络：X 40–75 mm、|Y| ≤45 mm、Z 1–44 mm，含连接件及传感器每车增重 ≤25 g。旋转包围盒检查连通、重叠和车体安装，误差 0.01 mm；不是可制造性证明，不能保证点接触、螺孔、装配空间、强度合格。统一刚性固定，未开放任意网格或三维倾角。最长前端距货物初始外接框 20 mm，两车起始 X 一致。
- `sensor_on` 省略或 null 不安装；整数为该车安装薄膜的零基板件编号。感应面为板正面中央 7.6 mm 圆片，突出 0.3 mm。仅本地控制器可接收该圆片正向压力量程内的近似读数，未安装返回 `None`，低于触发力为 0，超量程饱和，10 Hz 采样保持。没有模拟电阻曲线、迟滞或 ADC。基线不使用该读数调速。原始碰撞日志完全独立，不限幅。

## 硬件、报价与假设

价格为本次查阅快照和冻结实验费率，人民币计，美元按固定实验比例 7.0 折算，并非实时汇率或完整采购报价。`bill` 包含两台裸车、三块 micro:bit（含无线桥，按项目文档预算每块 157 元）、一台相机、选装传感器及零件。未计相机主机、线缆、供电、支架、物流、最低加工费、失败打样和人工。相机均为 CSI，普通 USB 电脑不能直接插用，假设已有兼容主机。

| 选择 | 规格及来源 | 价格依据 |
| --- | --- | --- |
| 车体 | [DFRobot ROB0148-CN](https://www.dfrobot.com.cn/goods-1802.html)，85×81×44 mm，75.55 g 裸车，双 N20 1:75 | 235 元/台。动态模型仍用原简化底盘，轮径、轮距、驱动力矩、装车质量等见 `unmeasured` |
| pi2 | [Camera Module 2](https://www.adafruit.com/product/3099)，IMX219，3280×2464，水平/垂直视场 62.2°/48.8° | $29.95，查阅时缺货 |
| pi3 | [Module 3 Standard](https://www.adafruit.com/product/5657)，IMX708，4608×2592，66°/41° | $29.25 |
| pi3_wide | [Module 3 Wide](https://www.adafruit.com/product/5658)，IMX708，4608×2592，102°/67° | $38.50 |
| SEN0297 | [DFRobot RP-C7.6-ST](https://www.dfrobot.com/product-1841.html)，30–1500 gf（约 0.294–14.71 N），估计 0.5 g | $3/片 |

[树莓派相机 3 官方规格书](https://datasheets.raspberrypi.com/camera/camera-module-3-product-brief.pdf)。实际渲染使用 1.24 m 高的理想针孔相机、标称垂直视场与基础分辨率（800×600 或 1024×576）乘以渲染倍数；水平视场由画幅推得。不是原生分辨率视频，不模拟镜头畸变、自动对焦和真实曝光。相同高度下广角使目标占用更少像素。

`assets/maqueen.png` 裁自 [DFRobot V4.0 官方产品图（细节 001）](https://ws.dfrobot.com.cn/Ft_UyiTuBXexsPidX45FeJhiF2oA)，仅作为本地实验实拍纹理；原图权利归原权利人，公开分发前请核实许可或换成自摄俯视照片。两车使用相同 UV 贴图，无发光色块、ID 图案或分割掩码。照片是裸板，不是装电池和主控后的完整实机。车辆视觉网格不参加碰撞。`Vision.locate` 对 RGB 画面做灰度模板匹配，按初始上下位置和上一帧近邻关联，再用货物颜色轮廓估计纵向位置；不读取 MuJoCo 坐标生成控制指令。仍有已知外观、固定视角、静态光照和背景等简化，旋转、遮挡或不同表面可能导致失跟。

## 材料与计费

由实体体积乘密度算质量。根件按支架套装收费，后续每件加固定安装费 0.4 元和 0.3 g。下列板、管、连接件费率是研究假设，不是供应商报价；板材按名义厚度，不含加工误差。所有材料沿用推板摩擦参数 0.55。

| 材料 | 密度 g/cm³ | 费用 |
| --- | ---: | --- |
| [PolyLite PLA](https://us.polymaker.com/products/polylite-pla) | 1.19 | 实心克数 × 1 元/g，参考[港中大（深圳）创客空间](https://library.cuhk.edu.cn/event/1128)；不含打印支撑 |
| [FR-4 参考板材资料](https://www.isola-group.com/wp-content/uploads/data-sheets/370hr.pdf) | 1.85（估计，非该资料实测） | 按厚度计板面积 + 周长 × 0.005 元/mm |
| [Easy Composites 碳纤维板](https://www.easycomposites.co.uk/high-strength-carbon-fibre-sheet) | 1.33（所选参考板材） | 按厚度计板面积 + 周长 × 0.015 元/mm |
| [Aalco 6061-T6 铝管](https://www.aalco.co.uk/datasheets/Aluminium-Alloy-6061-T6-Extrusions_145.ashx) | 2.70 | 规格单价 × 长度 + 两端切断费 |

## 支架、强度与损坏（physical-marsi/3）

每车 `mount` 可选 `standard`（默认，双 1 mm 铝角件、2 颗板端 M3、7 mm 垫圈，共 3 元/5 g）或 `reinforced`（双 1.5 mm 铝角件、4 颗板端 M3、9 mm 垫圈，共 5 元/8 g）。根件唯一、偏航为零、后表面 x=40。假定底盘锚点位于 (32, ±16, 39) mm。板厚 ≤8 mm，孔径 3.2 mm，板端孔 y=±16，标准 z=18、最小孔心边距 4 mm；加强 z=14 和 24、边距 5 mm。管件改用鞍夹，须覆盖 y=−21..21。套装质量分配到两个 L 形支架，参与惯量但不单独碰撞。不减去孔体积，不显式模拟螺丝、预紧和松动。孔位、载荷、价格均为实验假设，未实测，不是实物装配图。旧提交缺省使用标准套装，无法通过安装检查的旧设计需重新设计。

以本件及下游件最远边缘估算偏载。单支架载荷比例为 (1+最大横向偏移/半孔距)/2，支架极限按铝材屈服应力乘截面模量除以力臂和该比例。单颗板端螺丝的等效载荷比例再加入悬伸偏心矩项，并按孔排数分配。孔壁承压、边缘撕裂、冲切分别按 σdt、2τ(e−孔半径)t、πDτₚt 估算，再除以载荷比例；e 为最近孔心边距，D 为垫圈直径。材料参数见 `mount.assumed_mpa`。这是筛选代理模型，不预测真实断裂力。

`config/catalog.json` 的 `strength_policy` 冻结强度和弹性模量（MPa）：PLA 85.1/3283，FR4 530.9/21910，碳板 443/10300，铝管 240/70000。碳板用参考表的拉伸数据代替抗弯参数，铝管按屈服而非断裂。材料牌号、打印方向、铺层和连接工艺会影响实物，数值仅用于仿真筛选。回放旧提交按新目录重新计算。

1. 按到车体的最少连接次数建立承载路径，同层优先选择序号小的支撑，不分摊多支点载荷。把支撑包围盒投影到本件局部坐标，按安装区到本件及下游件外缘的最大悬伸估算各轴力臂 L。斜装、点接触和管夹均为近似。
2. 矩形件沿各轴取截面短边 t，长边取最多 10 mm 有效宽度 b，I=bt³/12。空心管仅沿管轴计算，I=π(D⁴−d⁴)/64，t 取外径。各非零悬伸的弯曲极限 F=2σI/(tL)，取最小值；无悬伸时仅检查连接。估算挠度取各轴最大 FL³/(3EI)，不改变刚体动力学。
3. `bill.strength[车号][件号].joint_limits_n` 列出板孔、螺丝、支架、底盘锚点或管夹的等效外力上限。仅非根件的二级连接仍简化为 60 N。所有连接和材料极限取最小值 `estimated_break_force_n`，除以安全系数 3 得 `allowable_force_n`。
4. 每毫秒按件累加任意方向的接触力模长，含地面、感应片及下游件，经安装路径传给父件。任一件严格超过允许值立即终止，记为 `hardware_failure`，不计成功。`result.failure` 标明首个超限件、步起点、力和限制模式，`result.part_loads` 记录所有件的峰值、估算挠度和损坏标志。此规则不等于实物已经断裂，不模拟碎片、疲劳、扭转或屈曲。

## 原始碰撞记录

- `contacts.csv`：每 1 ms 在 `mj_step` 后从 [mj_contactForce](https://mujoco.readthedocs.io/en/3.5.0/APIreference/APIfunctions.html#mj-contactforce) 读取推板、管件及感应片的逐点接触力。`step_start_ms` 是力对应的步起点，`contact_id` 仅在当前步有效。记录接触系三分量、世界系作用在零件上的三分量、位置、模长和对方几何体。没有接触的步不写此表。
- `steps.csv`：每个物理步，包括无接触的零值。`sum_norm_*` 为各点力模长之和，不是矢量合力、传感器读数或内部应力。`sensor_*` 仅供比较，空白表示未安装。
- `trajectory.csv`：20 Hz 视觉、控制和评测真值；`start.png`、`end.png` 是相机视图；`report.json` 包含设计、参数快照、费用、任务结果和按接触对象划分的峰值与时刻。无力滤波、限峰或接触特调。初始 300 ms 静置期间同样记录接触并检查损坏。
