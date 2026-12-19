# Physical MARSI · 零件与双车基线 v1

这是独立的 MuJoCo 实验，沿用 `multi_agent` 的任务尺寸、轮组、动作周期与停稳规则，不覆盖原项目。Agent 提交 `examples/example.json` 那样的设计，不直接编辑物理参数、单价或评分程序。本版包含设计编译器、RGB 基线控制和原始力记录，不含 LLM 搜索、损坏判定、弹簧或有限元。未做实机标定。

## 目录

- `experiment.py`：命令行入口、通信队列、仿真循环、接触记录与评分。
- `marsi/`：`design.py` 校验装配并计费，`parcels.py` 采样包裹，`scene.py` 生成场景，`baseline.py` 实现相机识别与两车控制。
- `config/`、`examples/`：硬件目录与可供 Agent 修改的设计示例。
- `assets/`、`tools/`：仿真贴图及包装纹理生成脚本。`runs/` 只存本地结果，不提交。

## 运行

Linux，Python 3.10，默认 EGL，可通过 `MUJOCO_GL` 改后端。建议在新虚拟环境安装 `python -m pip install -r requirements.txt`。本机验证环境为 MuJoCo 3.5.0、NumPy 1.26.4、OpenCV 4.12.0；新装环境固定兼容 NumPy 1.x 的 OpenCV 4.11。

```bash
cd PhysicalMARSI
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

由实体体积乘密度算质量。每件加固定安装费 0.4 元和 0.3 g。下列板、管、连接件费率是研究假设，不是供应商报价；板材按名义厚度，不含加工误差。材料只改变质量、外形、颜色和成本，沿用原推板摩擦参数 0.55，没有依据材料名虚构强度或断裂阈值。

| 材料 | 密度 g/cm³ | 费用 |
| --- | ---: | --- |
| [PolyLite PLA](https://us.polymaker.com/products/polylite-pla) | 1.19 | 实心克数 × 1 元/g，参考[港中大（深圳）创客空间](https://library.cuhk.edu.cn/event/1128)；不含打印支撑 |
| [FR-4 参考板材资料](https://www.isola-group.com/wp-content/uploads/data-sheets/370hr.pdf) | 1.85（估计，非该资料实测） | 按厚度计板面积 + 周长 × 0.005 元/mm |
| [Easy Composites 碳纤维板](https://www.easycomposites.co.uk/high-strength-carbon-fibre-sheet) | 1.33（所选参考板材） | 按厚度计板面积 + 周长 × 0.015 元/mm |
| [Aalco 6061-T6 铝管](https://www.aalco.co.uk/datasheets/Aluminium-Alloy-6061-T6-Extrusions_145.ashx) | 2.70 | 规格单价 × 长度 + 两端切断费 |

## 观察碰撞，不做处理

- `contacts.csv`：每 1 ms 在 `mj_step` 后从 [mj_contactForce](https://mujoco.readthedocs.io/en/3.5.0/APIreference/APIfunctions.html#mj-contactforce) 读取推板、管件及感应片的逐点接触力。`step_start_ms` 是力对应的步起点，`contact_id` 仅在当前步有效。记录接触系三分量、世界系作用在零件上的三分量、位置、模长和对方几何体。没有接触的步不写此表。
- `steps.csv`：每个物理步，包括无接触的零值。`sum_norm_*` 为各点力模长之和，不是矢量合力、传感器读数或内部应力。`sensor_*` 仅供比较，空白表示未安装。
- `trajectory.csv`：20 Hz 视觉、控制和评测真值；`start.png`、`end.png` 是相机原始输入；`report.json` 包含设计、参数快照、费用、任务结果和按接触对象划分的峰值与时刻。无力滤波、限峰、接触特调、损坏判定或碰撞早停。初始 300 ms 静置期间同样记录接触。
