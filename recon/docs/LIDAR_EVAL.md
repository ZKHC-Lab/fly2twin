# 激光雷达参照地图与点云误差评测

2026-10-30 · 面向离线重建维护者

## 口径

clean global 5 cm 首点地图；所有融合点找最近的参照点，恒等变换，不配准；全部点汇总后取 P50/P90；不是点到平面距离。

最近邻由 SciPy cKDTree 计算，每批 100000 点、workers=4；距离先转换为 float32，再以 NumPy median / percentile（默认 linear）计算全点 P50/P90，单位米。不剔除远点、不逐帧平均、不做 ICP。空输入或非有限输入报错，不静默过滤。

阈值用严格小于 0.05、0.10、0.20 m。每个阈值下，`within_distance_fraction`（P）是有参照点在范围内的融合点比例；反向查最近邻得到 `completeness`（C），即范围内有融合点的参照点比例；`f_score` 是两者的调和平均值 2PC/(P+C)，都为零时取零。**完整度以传入的全部参照点为分母**，不按相机可见性裁剪；只评部分帧时仍用同一份参照。不同参照范围或采样密度的分数不能直接比较。

世界 z 分层为 `<1`、`[1,2)`、`[2,3)`、`[3,4)`、`>=4` m；空层 n=0、P50/P90=null。世界 z 不是相对地板高度，也不是源观测的光轴深度。分层和 P50/P90 仍只统计融合点到参照的距离。

## 同一射线上的第一层表面

[first_surface_score](../evaluation/first_surface.py) 是单独的 PyTorch 评价接口，不改变已有 `lidar-*` 命令和训练损失。调用方提供同一相机、同一组像素的首层位置，不能把最近点距离或合成颜色的平均深度当首交点。两侧统一用光轴深度或沿射线距离，所有阈值和结果沿用输入长度单位。需要安装含 PyTorch 的环境。

```python
from recon.evaluation.first_surface import first_surface_score

# z、target 同形状；observed 是只由参考测量确定的布尔张量。
errors = first_surface_score(z, target, observed, horizon=4.0, miss_cost=0.10)
# 多假设时，z_hits 与 weights 在 target 形状之后多一维，允许交点无序。
scores = first_surface_score(z_hits, target, observed, horizon=4.0, miss_cost=0.10, mass=weights)
```

返回按行优先顺序展平的可评价射线分数，越小越好；跨批次使用总和除以可评价射线总数。没有观测时返回空向量，不能记成误差零。值为 `+inf` 表示已知没有命中；传感器缺测、没有激光回波或不可靠的参考，应由调用方明确设置 `observed=False`。预测缺面不能据此改变分母。

确定表面用截断到 `horizon` 的首层绝对差，若一侧在量程内命中而另一侧没有，再加 `miss_cost`。恰好命中量程端点不等于没有面。多假设用首层深度累积分布与测量阶跃函数之差的平方在整个量程上的积分，再加端点命中概率的平方误差乘 `miss_cost`；权重非负、和不超过 1，剩余概率视为未命中，不重新归一化。积分按真实交点位置排序、逐区间计算。多层光学颜色的合成系数不是已校准的首层概率，若以它们计算，只能解释为候选分布的分数。

## 三角网格的连接检查

用 [triangle_topology](../evaluation/mesh_topology.py) 检查实际读回的网格索引，不依赖雷达参照。传入非空 `F×3` 的 PyTorch `int32` 或 `int64` 张量和顶点总数，数组计算保留在输入设备上。索引从 0 开始；越界或同一三角形内有重复索引会报错，不静默删面。

```python
from recon.evaluation.mesh_topology import triangle_topology

stats = triangle_topology(faces, len(vertices))
```

连通分量按共享无向边划分，只在一个顶点接触不算连通。单面边计入 `boundary_edges`，超过两面共用的边计入 `nonmanifold_edges`。`nonmanifold_vertices` 包括这些边的端点，以及虽不在这类边上、但周围三角形分成多个不相连扇区的顶点（`disconnected_fan_vertices`）。单个开放扇区合法。因此两只封闭外壳只共用一个顶点时，非流形边数为零，非流形顶点数仍为一。

`inconsistent_winding_edges` 只统计恰有两面但两面沿边同方向的边。`duplicate_faces` 不区分朝向，统计每组同一三角形除第一份以外的数量；原面全部保留参与计数。`unused_vertices` 不算异常扇区。接口不焊接同坐标顶点，不检查几何零面积、自交、边界实际长度或缺面。仅凭边和顶点计数不能认定网格是封闭实体。

## 安装与调用

```bash
python -m pip install -e '.[lidar]'
recon lidar-reference --bag recording.bag --out reference.npz
recon lidar-distance --cloud initial.npz --reference reference.npz --out result.json
# 外参文件内容为 JSON 4×4 矩阵，话题可替换：
recon lidar-reference --bag recording.bag --out calibrated.npz \
  --lidar-topic /livox/lidar --odometry-topic /Odometry \
  --body-from-lidar T_BL.json
```

四个 `lidar-*` 命令只新建文件，重跑时请换输出名或目录。生成参照的 `--out` 必须以 `.npz` 结尾，还会写同名 `.json`；其余命令的 `--out` 按原名写 JSON。`--cloud-out` 沿用 NumPy 的命名方式，末尾不是小写 `.npz` 就追加该后缀，例如 `cloud.v1` 写到 `cloud.v1.npz`。

计算前检查所有实际输出路径，包括 `--run` 模式。输出不能重名、互为上级目录或占用已有路径（含指向输入的软链接、硬链接和悬空软链接）。Python 入口也不覆盖已有文件。写入时逐个独占创建；若计算期间另一个进程先创建了目标，本次写入报错，已经写出的其他文件保留。

`rosbags` 和 `numba` 只在生成参照时导入；未安装时提示安装 `[lidar]`。距离评测仅需基础 NumPy/SciPy；PLY 使用仓库已有 scalar-vertex reader，不新增 plyfile 依赖。

[模块](../evaluation/lidar.py) 仅公开两个入口：

- `build_reference(bag, out_npz, *, lidar_topic='/livox/lidar', odometry_topic='/Odometry', body_from_lidar=None) -> dict`：读取 ROS1 bag 两遍，返回统计并写压缩 NPZ 与同名 JSON。NPZ 包含 float32 `points`、int64 `voxel_key`、int32 `witness_scan_a/b`。JSON 含点数、扫描数、完整 NPZ 文件 SHA-256、过滤计数、里程计去重统计、参数和耗时。不生成移除点缓存。
- `distances(cloud_points, reference) -> dict`：两参数均可为 Nx3 数组或 NPZ/PLY 路径；NPZ 使用 `points` 数组。返回 `n/p50/p90`、`within_distance_fraction`、`completeness`、`f_score`（米阈值字符串键）、`height_layers` 和参照点数。无坐标变换或尺度拟合。

`body_from_lidar` 按项目 T_AB 约定是 **T_BL，即 LiDAR → body**，不是逆矩阵。None 保留历史 `Ry(+25°) * (p + [-0.011,-0.02329,0.04412])`；平移项是 `Ry(+25°)*offset`，不能直接把 offset 当 T_BL 的平移列。自定义矩阵必须为刚性 4×4。默认仅对应历史装配，不是通用 Livox 标定；其他装配应提供实测外参。

## 交付包评测：机载与落地精修两条路径

给机载交付包（`drone3d_onboard.export` 的输出）出一份带输入摘要的距离结果，各一条命令。每帧属于哪个窗口，按 manifest 里 `frames[].source_frame_id` 对窗口文件的 `frame_ids` 查（源帧号不等于包里的行号：没有位姿的帧不进包，但占一个源帧号）。点云不用读 `cloud.ply`，而是从包里的逐帧深度（`cache/depth_m.npy`、`cache/good.npy`）、位姿和窗口文件重新融合，融合与机载导出是同一个函数（`recon_core.fusion.colored_cloud`，2 cm 体素，默认不设点数上限，和导出一样）。不加回访修正时，融合出的点和包里的 `cloud.ply` 逐位相同（office_gs_01 的包实测，当时导出和评测都限 1000000 点；2026-12-21 以前导出的包要逐位对上，评测时加 `--max-points 1000000`）。颜色不参与距离，所以不读图像。

```bash
# 机载：包里的激光惯导位姿；回访修正（recon_core.revisit）在这里解，和导出默认一样
recon lidar-onboard --package <交付包> --reference reference.npz --out onboard.json
# 落地精修：同一份深度和掩码，换成落地 BA 的位姿，回访修正按新位姿重解
recon lidar-landing --package <交付包> --reference reference.npz --out landing.json            # 用包里完成的 onboard_ba
recon lidar-landing --package <交付包> --poses cameras.npz --reference reference.npz --out poses.json   # 或指定位姿文件
# 离线做法：用 recon 跑过 fuse 阶段的运行目录（离线位姿、深度和训练帧），不再读交付包
recon lidar-landing --run <运行目录> --reference reference.npz --out offline.json
```

共用选项：`--no-revisit` 不做回访修正；`--max-points` 点数上限（默认 0，即不设上限，评测全部 2 cm 体素点，和导出一样；给正数时放大体素直到不超过该点数；2026-12-21 以前默认 1000000）；`--frames` 只用这些帧（`.npy` 或带 `frame_ids` 的 `.npz`）；`--cpu` 用 NumPy 做多视一致性检查（机载端的做法），不加则用 GPU 版本（决策与 NumPy 版相同，见 `recon/fusion/gpu.py`）；`--verify-package` 先按 manifest 里的哈希检查包内全部文件；`--cloud-out` 另存被评测的点云。`--poses` 的文件要有 `frame_ids` 和 `c2w`，按帧号对应包里的帧，缺帧报错；位姿不是有限数的帧和没有窗口归属的帧会被丢掉并记在结果里。

`--run` 与 `--package`、`--poses` 互斥：读取运行目录的深度缓存、相机和训练帧集合，内参按 `recon.pipeline.fuse` 的做法缩放到深度图尺寸。自行推理用本地 `depth/windows.json`；用了外部深度缓存时读 `depth/source.json` 所指文件夹里的窗口表（摘要仍记为 `depth/windows.json`）。若 `fuse/scales.npz` 含 `revisit_log_scale`，按训练帧顺序取出对应值，先撤销旧倍率。`--no-revisit` 到此为止，默认按本次帧集和位姿重解。深度、窗口和尺度方法都可能与交付包不同，两条落地做法的数字不能互相替代。

`--run` 不代替用户核实位姿来源。结果中的 `fusion.offline_scale_mode` 为 `window` 或 `frame`。关闭回访只撤销回访修正，不撤销离线逐帧尺度。

包已经带回访修正时（`poses.npz` 有 `revisit_log_scale`，即用现在的导出生成的包），机载路径直接用包里的深度，不再解第二遍；落地路径先把旧修正除掉，再按新位姿重解。回访修正只改深度尺度，不改位姿。

结果 JSON 在 `distances` 的字段之外加：`p50_cm`、`p90_cm`；`cloud`（点数、体素边长、float32 坐标字节的 SHA-256）；`fusion`（帧数、窗口数、回访修正的来源和摘要、设备、被丢掉的帧数）；`inputs`（包 manifest、参照、位姿文件的 SHA-256，代码提交号和已跟踪文件是否有改动）；`scope`（口径说明）。结果里没有耗时和时间戳，同一输入两次运行的 JSON 逐位相同；GPU 与 CPU 融合在五个真实交付包上点云逐位相同（`xyz_float32_sha256` 相同）；没有在 Jetson Orin NX 上测过。

回归测试 [tests/test_package_eval.py](../../tests/test_package_eval.py) 在合成的长方体房间包上钉住两条路径的点数、P50、P90、阈值比例和点云哈希，并检查输入摘要、重复运行逐位一致、包自带回访修正时不重复修正、命令行写出结果文件。只在 CPU 上跑。

## 参照生成参数与顺序

算法移植自早期研究脚本（雷达参照生成，以及流式点云评测的 prepare/global_reference，来源见文末），默认参数保持原值：

1. 扫描占据统计：全部扫描的有限点、传感器距离 ≥0.5 m，每扫描每 10 cm 传感器体素计一次，无距离上限。出现扫描数 ≥ceil(0.2×全部扫描数) 的体素视为传感器固定体素。
2. 里程计按 header 时间稳定排序；同时间戳不同 position/quaternion 报错。距上个保留位姿 <150 ms 且完整 position/quaternion 完全相同则移除。纯旋转不会因位置未变而被删。
3. 逐点时间为 CustomMsg `timebase + offset_time`（ns），不是 bag 接收时间或扫描 header。依次移除非有限点、里程计覆盖范围外点、距离 <0.5 m 点、固定传感器体素点。不加 rear wedge，不做射线清理。
4. 在逐点时间做线性平移和 quaternion SLERP，先传感器刚性变换再放入原 LIO 世界系；禁止逐点外推。扫描中点是首末点时间的整数均值，仅计算雷达原点时将中点裁到轨迹覆盖范围。
5. 世界 5 cm 体素按 `floor(world/.05)` 编码。每扫描每体素保留最早合格真实点，不取质心；键在 float64 坐标上计算，代表点随后存 float32。float32 舍入可能跨体素边界，不据存储点重新计算键。
6. 同世界体素必须存在一对扫描，**同时**满足中点时间差 ≥10 s、世界雷达原点间距 ≥1 m。不是独立时间/空间极值判据。稳定排序后保留最早合格扫描的代表点，输出按体素键升序；见证扫描对也保留原搜索次序。

资源限制由调用者设置，导入模块不改线程或 CUDA 环境。16221 扫描的内部 ID 使用 uint16 降低内存，更多扫描使用 int32；输出见证仍为 int32，不改变数值或顺序。重访搜索通过稳定排序索引访问原数组，避免物化排序后的键和扫描 ID 副本，搜索次序与原实现相同。与旧脚本相比，省去准备 NPZ 往返、绘图、移除点缓存及硬编码磁盘守卫；保留原评测对已去重轨迹的第二次构造。传感器刚性变换保留先加 offset 再旋转的浮点运算次序。

## 测试

在装好 recon 依赖（含 gsplat）的环境里运行 `CUDA_VISIBLE_DEVICES='' python -m pytest -q -p no:cacheprovider tests recon_core/tests`。[合成测试](../../tests/test_lidar_eval.py) 覆盖分位数与严格阈值、世界 z 边界及空层、无效点输入、CustomMsg 字节解析、位姿去重/冲突/禁止外推、联合重访与索引等价、合成 Reader 的完整生成与自定义话题/外参、PLY CLI 和缺少可选依赖报错；不依赖真实 bag。

## 适用范围

需要同一次录制的 Livox CustomMsg 与 LIO nav_msgs/Odometry ROS1 bag，输入融合点必须已经位于该次录制的 LIO 世界系，单位米。不同录制或 FAST-LIO 重启后的参照不可直接混用。世界轴、尺度或外参错误不会在评测时自动修正。

参照本身依赖 LIO，不是独立位姿真值；相同 LIO 位姿放置的点云可能受偏向。重访过滤也排除稀疏重访的真实表面；5 cm 采样有有限底限。不同录制的数字不能直接比较算法优劣。本模块不提供局部点到平面误差、光轴深度分层或可见域裁剪。
