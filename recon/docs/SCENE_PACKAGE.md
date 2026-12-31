# 飞境场景包（.f2t）接口协议 1.0

2026-12-21 · 面向把飞境重建结果接进仿真器、场景编辑器等平台的开发者

飞境重建完成后，用一条命令把结果打成一个场景包文件（`.f2t`）。接入方用仓库里的读包模块（单个文件，只用 Python 标准库，可以直接拷走）校验并取出三维高斯模型和相机，按“+Z 朝上、1 个单位 = 1 米”导入。重建和导入是两个独立的步骤：重建以小时计，打包以秒计，导入方不需要等重建，也不需要装飞境。

```text
采集数据 ──recon run──▶ 导出目录 ──recon package build──▶ scene.f2t ──读包模块──▶ 接入方导入
                                    （或 recon run --package 一步完成）
```

本协议分三部分：生产方怎么调用（第 1 节）、包里有什么（第 2 节）、接入方怎么读（第 3 节）。第 4 节是已验证和未验证的范围。文中“必须”是硬性要求，读包模块会检查。

## 1. 调用接口（生产方）

接入方和飞境一般不在同一个 Python 环境里（飞境的重建环境带 PyTorch、CUDA 和模型权重），所以用子进程调用命令行，用文件交换结果。命令都在仓库根目录、飞境的 Python 环境里运行，`recon …` 即 `python -m recon.cli …`；安装见 [INSTALL.md](INSTALL.md)。

### 1.1 从采集数据到场景包：`recon run`

```bash
recon run --config my_scene.yaml --package my_scene.f2t --events my_scene.events.jsonl
```

| 参数 | 含义 |
| --- | --- |
| `--config` | 重建配置（YAML）。从 [configs/](../../configs) 的预设复制，填写输入（`video`、`manifest`、`delivery` 三选一）、`output`（输出目录）和 `depth.weights`（VGGT-Omega 权重）；YAML 里的相对路径相对 YAML 文件所在目录。可选 `export.name` 作为场景名。全部配置项见 [INPUTS.md](INPUTS.md) |
| `--package FILE` | 导出阶段完成后把结果写成场景包。文件已存在时立即退出（状态 2），不开始重建 |
| `--events FILE` | 把进度写成事件流，见 1.4 |
| `--through STAGE`、`--only STAGE` | 只跑到某个阶段、只跑某个阶段。带 `--package` 时必须走到导出阶段 |

- 七个阶段按顺序全部要跑：prepare → pose → depth → fuse → train → eval → export，各阶段做什么见 [PIPELINE.md](PIPELINE.md)。标准输出的最后一行是运行目录。
- **重跑与缓存**：同一配置再跑，已完成的阶段直接复用（事件里 `state` 为 `cached`）。飞境的代码只要有改动（包括升级版本），缓存就失效，整条流程从头重算。已有导出、只想重新打包时用 1.2。
- **取消**：结束进程即可（SIGTERM）。被打断的阶段会留下不完整的目录，同一 `output` 再跑会报 `Incomplete stage`：换一个 `output`，或删掉 `<运行目录>/<阶段名>/` 后再跑。训练阶段例外，再跑时从最近的检查点续训。同一个 `output` 不要同时跑两个进程。
- **资源与用时**：需要 NVIDIA 显卡（至少 8 GB）。手机视频预设约占 10–12 GB 内存（1200 帧），画面运动多的长视频帧数更多，占用随之上升。用时以小时计：在服务器上，一段 1200 帧的 4K 手机视频，位姿阶段用了 85 分钟；训练 63 000 步时每步约 18 ms（[PERFORMANCE.md](PERFORMANCE.md)）。
- **许可**：深度模型 VGGT-Omega 采用 FAIR 非商业研究许可，对用它得到的输出也有商用限制，所以用它重建出的场景包不能不受限制地商用，见 [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)。

### 1.2 只打包：`recon package build`

```bash
recon package build SOURCE -o FILE [--name NAME] [--no-cloud] [--no-thumbnail] [--overwrite]
```

`SOURCE` 可以是导出目录（含 `scene.json`）、运行目录（含 `export/`），或输出目录（按其中的 `latest.json` 找最新一次运行）。只用飞境的基础依赖（NumPy、SciPy、PyYAML），生成缩略图时用 OpenCV；不用显卡。

| 情况 | 打包怎么做 |
| --- | --- |
| 导出是 +Z 朝上（无人机激光惯导场景） | `gaussians.ply` 逐字节原样拷贝 |
| 导出的上方向不是 +Z（只用图像重建的场景，上方向是拟合出的地面法向或图像里的重力方向） | 绕原点做一次最小旋转，把上方向转到 +Z。高斯中心、朝向、1–3 阶球谐系数、相机和点云一起转，从任何机位看到的画面不变。旋转矩阵写进 `frame.package_from_export` |
| 导出单位不是米（`units: arbitrary`） | 拒绝打包 |
| 尺度和上方向的来源 | 取自导出的 `scene.json`；2026-12-15 之前的导出没有这两项记录，运行目录在导出旁边时改读运行目录的 `pose/report.json`。两处都没有、上方向又不是 +Z 时，按“只由图像重建、尺度是假设”处理 |
| 场景名 | `--name`，其次导出里的 `export.name`，再次输出目录名；超过 80 个字符时截断 |
| 缩略图 | 导出记录的起始视角那一帧（没有时用第一张训练帧）的原始照片，长边缩到 640 像素以内；运行目录不在导出旁边、找不到照片时不放 |

- 先检查目标盘的剩余空间（包的大小加 256 MiB），不够就报错。写到 `FILE.partial`，整包重新读一遍、核对全部 SHA-256 之后才改名为 `FILE`，所以 `FILE` 要么不存在，要么完整。
- 标准输出是一个 JSON 对象：`ok`、`scene_id`、`name`、`gaussians`、`cameras`、`scale_measured`、`up_reliable`、`warnings`、`import_args`、`bytes`、`notes`（打包时的说明，如旋转了多少度、为什么没放缩略图）；失败时是 `ok: false`、`code`、`message`。
- 用时（开发机实测）：140 万个高斯、无需旋转的包（369 MB）3.6 s；220 万个高斯、需要旋转的包（549 MB）15.5 s，峰值内存 1.6 GB。

`recon package verify FILE` 和 `recon package info FILE` 与读包模块的同名命令相同（3.3）。

### 1.3 退出状态

| 状态 | 含义 |
| --- | --- |
| 0 | 成功 |
| 1 | 失败。`recon run`：标准错误里有 Python 回溯，`--events` 的最后一行是 `finished`、`ok: false`；`recon package`：输出的 JSON 里 `ok: false`，`code` 说明原因 |
| 2 | 命令行用法错误：参数缺失或冲突、`--package` 指定的文件已存在 |
| 被信号结束 | 按操作系统约定（Python `subprocess` 里是负的信号编号，如 −15）；事件流没有 `finished` 行 |

### 1.4 进度事件（`--events`）

每行一个 JSON 对象，写完一行立即刷新。请给事件流独立的文件名，不能与输入或场景包共用。仅新建文件、空的普通文件和可识别的旧事件流可用；旧事件流逐行检查后才清空。拒绝软链接、多硬链接、特殊文件和非事件内容，拒绝时退出 2，不写这个文件。每个对象都有 `event` 和 `time`（UTC，ISO 8601，毫秒，以 `Z` 结尾）。

| `event` | 什么时候 | 其他字段 |
| --- | --- | --- |
| `run` | 运行目录确定后，第一行 | `run`：运行目录的绝对路径；`stages`：这次要经过的阶段 |
| `stage` | 每个阶段开始、复用、结束 | `stage`；`index`（从 1 起）和 `count`；`state`：`running`、`resuming`（训练从检查点续）、`cached`（复用）、`done`（带 `seconds`） |
| `package` | 打包开始和结束 | `state`：`running` 或 `done`；`path`；`done` 另带 `bytes`、`scene_id`、`warnings`（警告代码列表） |
| `finished` | 最后一行 | `ok`。成功时带 `run` 和 `package`（没打包时为 `null`）；失败时带 `error`：异常类型和消息 |

```json
{"event": "run", "time": "2026-12-21T03:10:02.114Z", "run": "/data/out/office/5c1e…", "stages": ["prepare", "pose", "depth", "fuse", "train", "eval", "export"]}
{"event": "stage", "time": "2026-12-21T03:10:02.120Z", "stage": "prepare", "index": 1, "count": 7, "state": "running"}
{"event": "stage", "time": "2026-12-21T03:12:40.551Z", "stage": "prepare", "index": 1, "count": 7, "state": "done", "seconds": 158.4}
{"event": "package", "time": "2026-12-21T05:41:09.020Z", "state": "done", "path": "/data/office.f2t", "bytes": 368982141, "scene_id": "GS_91118848969e4e18f30fc5fa", "warnings": []}
{"event": "finished", "time": "2026-12-21T05:41:09.031Z", "ok": true, "run": "/data/out/office/5c1e…", "package": "/data/office.f2t"}
```

- 进度只到阶段一级，不给百分比：各阶段用时差两个数量级，按阶段估百分比会误导。显示“第几步 / 共几步”和已用时间即可。
- 进程结束了却没有 `finished` 行（被结束、断电），按失败处理。
- 以后的版本可能增加事件类型和字段；不认识的事件跳过即可。

## 2. 包格式 1.0

### 2.1 容器

- 包是一个 ZIP 文件，扩展名用 `.f2t`。生产方写入时不压缩（PLY 是浮点数据，压缩收益小，不压缩可以边读边导入）；读取方必须同时支持不压缩和 deflate 两种方法。不能加密。超过 4 GiB 时用 ZIP64。
- 成员必须是平铺的文件名，满足 `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`：没有目录、`/`、`..`，名字不能重复。
- `manifest.json` 是第一个成员。
- 解压出来的目录（同样的文件）也是合法的包，读包模块两种都能打开。

| 成员 | 必需 | 内容 |
| --- | --- | --- |
| `manifest.json` | 是 | 清单，2.2 |
| `gaussians.ply` | 是 | 三维高斯模型，2.4 |
| `cameras.json` | 是 | 采集相机，2.5 |
| `cloud.ply` | 否 | 多视一致性融合点云，2.6 |
| `thumbnail.jpg` | 否 | 缩略图，JPEG，长边不超过 640 像素 |

清单 `files` 里没有列出的成员，读取方必须忽略。

### 2.2 manifest.json

UTF-8 JSON 对象，不超过 1 MiB。可选字段缺省时整个键不出现。

| 字段 | 类型 | 必需 | 含义 |
| --- | --- | --- | --- |
| `format` | 字符串 | 是 | 固定为 `fly2twin.scene-package` |
| `format_version` | 字符串 | 是 | `"主版本.次版本"`，本协议为 `"1.0"`；兼容规则见 2.8 |
| `created_utc` | 字符串 | 是 | 打包时间，ISO 8601，UTC |
| `producer` | 对象 | 是 | `name`（`Fly2Twin`）、`command`、`version`（飞境版本），可选 `revision`（源码提交号） |
| `scene` | 对象 | 是 | `name`：场景名，1–80 个可打印字符，首尾无空格；可选 `subtitle` |
| `source` | 对象 | 否 | `kind`（`recon export`）、`export_schema_version`、`run_fingerprint`（运行目录名，没有时为 `null`），只用于追溯 |
| `frame` | 对象 | 是 | 坐标系，2.3：`units`（必须为 `meters`）、`up_axis`（必须为 `+Z`）、`handedness`（必须为 `right`）、`package_from_export`（4×4 矩阵，行优先）、`export_world_up`（导出记录的上方向，单位向量）、`rotation_deg`（打包时转了多少度） |
| `scale` | 对象 | 是 | `measured`：米制尺度是否来自测量（激光惯导等米制位姿为 `true`；步速、相机高度等假设为 `false`）；`source`：来源说明；可选 `assumption`：导出记录的尺度假设原文 |
| `up` | 对象 | 是 | `reliable`：上方向是否可靠；`source`：来源说明 |
| `warnings` | 数组 | 是 | 每项 `{code, message}`，可以为空，见下表 |
| `bounds` | 对象 | 是 | 重建范围：`min`、`max`（各 3 个数，米），`percentiles`（各轴取的分位数，现为 0.5 和 99.5），`source`（由哪个文件算出） |
| `gaussians` | 对象 | 是 | `count`：高斯个数；`sh_degree`：球谐阶数 0–3 |
| `cameras` | 对象 | 是 | `count`：相机个数；`train_count`：参与 3DGS 训练的相机个数 |
| `cloud` | 对象 | 有 `cloud.ply` 时 | `count`：点数 |
| `thumbnail` | 对象 | 有 `thumbnail.jpg` 时 | `frame_id`、`width`、`height` |
| `initial_view` | 对象 | 否 | 建议的起始视角：`frame_id`（`cameras.json` 里的一帧）、`position`、`look_at`（包坐标，米） |
| `files` | 对象 | 是 | 除清单外每个成员一项：`{"bytes": 字节数, "sha256": 小写十六进制}`。`gaussians.ply` 和 `cameras.json` 必须列出；可选成员列出与否必须和对应的清单字段一致 |

| 警告代码 | 什么时候出现 | 接入方应做的 |
| --- | --- | --- |
| `scale_assumed` | `scale.measured` 为 `false`：米制尺度来自假设（手机视频按走动中位速度 1 m/s，纯图像按相机离地高度），或导出没有记录来源 | 导入前把 `message` 给用户看，请他用一个已知尺寸核对；允许改尺度。偏差可能很大：两段手机视频按步速假设换算后，相机离地的中位高度是 9.6 和 3.2 个单位，而手持拍摄实际约 1.2–1.6 m，尺度大了约 2–7 倍 |
| `up_uncertain` | `up.reliable` 为 `false`：上方向由图像估计，结果不可靠 | 导入后请用户检查地面是否水平 |

`message` 是给最终用户看的中文说明；对接逻辑以 `code` 为准。以后的次版本可能增加新的代码，不认识的代码照样显示 `message`。

### 2.3 坐标系

- **包坐标系**：右手系，单位米，+Z 朝上（与重力相反，可靠程度见 `up`）。原点与导出相同，没有移到地面或场景中心。激光惯导场景就是激光惯导的地图坐标系，与同一次飞行的其他产物（如激光雷达地图）坐标一致。
- **与导出的关系**：`p_包 = package_from_export · p_导出`（齐次坐标）。1.0 版里它只含旋转，不平移、不缩放；+Z 朝上的导出是单位阵。它的逆把包坐标换回导出坐标。
- **离原点的距离**：PLY 用 float32 存坐标，渲染器多半也用 float32，坐标离原点超过约 1 km 时会明显失真（[避坑文档](PITFALLS.md)第 9 条）。现有场景都在 0.4 km 以内。
- **相机**：相机坐标轴 x 向右、y 向下、z 向前（OpenCV 约定）；`c2w` 把相机坐标映射到包坐标。
- **换到别的引擎**由接入方负责。位置、高斯朝向和球谐必须一起变换；带镜像的换算（换手性，例如右手系到左手系）还要相应变换四元数和球谐。

### 2.4 gaussians.ply

标准 3DGS 格式（与 INRIA 3DGS、gsplat 相同）：

- 必须是 `binary_little_endian 1.0`，只有一个 `vertex` 元素，所有属性都是 `float`（float32），文件在最后一个顶点处结束。
- 必需属性：`x y z`（中心，米）；`f_dc_0..2`（0 阶球谐，三个颜色通道）；`opacity`（不透明度的 logit，即 sigmoid 之前的值）；`scale_0..2`（三个轴长的自然对数，米）；`rot_0..3`（朝向四元数，顺序 w x y z，不保证单位长度，使用前归一化）；`f_rest_*`：`sh_degree` 为 d 时共 3K 个，K = (d+1)² − 1（0、9、24、45 个），按通道连续存放：`f_rest_{c·K + k − 1}` 是颜色通道 c（0 红、1 绿、2 蓝）的第 k 个系数（k = 1..K）。另有全为 0 的 `nx ny nz`。
- 颜色：`RGB = 0.5 + Σ_k Y_k(d) · f_k`，Y 是 3DGS 和 gsplat 使用的实球谐基，d 是从相机中心指向高斯中心的单位向量（包坐标）。
- +Z 朝上的导出，这个文件与导出目录里的 `gaussians.ply` 逐字节相同。

### 2.5 cameras.json

```json
{"convention": "…", "frames": [{"frame_id": 0, "split": "train", "timestamp_ns": 1793270763269182682,
  "width": 1280, "height": 720, "K": [[908.8, 0, 645.9], [0, 907.1, 358.7], [0, 0, 1]],
  "c2w": [[…], […], […], [0, 0, 0, 1]]}]}
```

| 字段 | 含义 |
| --- | --- |
| `frame_id` | 整数，包内唯一 |
| `split` | `train`：参与 3DGS 训练；`test`：留出的测试视角，没有参与训练 |
| `timestamp_ns` | 可选，拍摄时间，整数纳秒。超过 2^53，JavaScript 读成数字会丢精度，只适合显示 |
| `width`、`height` | 采集图像的像素尺寸 |
| `K` | 3×3 针孔内参，像素单位，对应上面的尺寸；与训练和渲染所用的一致（gsplat 把像素 (u, v) 的中心放在 (u + 0.5, v + 0.5)），没有畸变参数 |
| `c2w` | 4×4，行优先，最后一行是 0 0 0 1，旋转部分是正交、行列式为 +1 的旋转矩阵 |

相机中心是采集设备实际到过的位置，可以作为出生点、起始视角和巡航路线的候选。离开采集路线 1 m 以上，3DGS 画面会明显变差（[拍摄指南](CAPTURE.md)）。

### 2.6 cloud.ply

`binary_little_endian 1.0`，一个 `vertex` 元素，`x y z` 为 float32（米，包坐标），`red green blue` 为 uint8。这是交付点云：多视一致性融合的结果，只保留离相机 0.3–4 m 的深度，2 cm 体素合并，点数超过上限时体素放大（[PIPELINE.md](PIPELINE.md) 的 Fusion 一行）。适合做几何参照和碰撞检查，不适合直接显示。

### 2.7 SHA-256 与场景标识

`files` 里每个成员都有 SHA-256，读取方校验后才能使用（3.2 的 `verify`）。`scene_id` = `"GS_"` + `gaussians.ply` 的 SHA-256 的前 24 个十六进制字符：同一份高斯模型，不论是从包导入还是直接导入 PLY，标识都相同，可以用来去重。

### 2.8 版本与兼容

- 读取方遇到不认识的主版本必须拒绝（`unsupported_version`）；次版本更高时照常读取，忽略不认识的字段和成员。
- 同一主版本内，生产方只增加可选的字段、成员、事件和警告代码，不删除、不改名、不改含义和单位。改动成员格式或坐标约定，主版本加一。
- 场景包和导出目录（`scene.json` schema 2，[INPUTS.md](INPUTS.md) 的 Display contract）是两份契约：导出目录随重建管线演进，打包这一步负责把它换算成本协议。接入方只依赖本协议。

## 3. 读包接口（接入方）

### 3.1 拿到读包模块

[recon/scenepkg/reader.py](../scenepkg/reader.py) 是单个文件，只用 Python 3.8 及以上的标准库，不依赖飞境的其他代码，可以原样拷进自己的项目（例如改名为 `fly2twin_scenepkg.py`，保留文件头的许可证声明）。装了飞境的环境里也可以 `from recon.scenepkg import open_package`。

### 3.2 Python 接口

| 调用 | 作用 |
| --- | --- |
| `open_package(path)` | 打开 ZIP 包或解压出的目录，检查容器和清单，返回 `ScenePackage`；不合格时抛出 `PackageError` |
| `package.manifest` | 清单（dict） |
| `package.verify(hashes=True)` | 全部检查：成员是否齐全、大小、PLY 头和清单是否一致、`cameras.json` 的内容、缩略图格式，`hashes=True` 时再核对每个成员的 SHA-256。返回不影响使用的提示（如次版本更高、有未列出的成员）；不合格时抛出 `PackageError` |
| `package.names()`、`size(name)`、`open(name)` | 列出成员、成员字节数、以二进制流读取成员（ZIP 成员读到末尾时还会核对 CRC-32） |
| `package.read_json(name, limit)` | 读取 JSON 成员，超过 `limit` 字节时报错 |
| `package.extract(name, dest)` | 把一个成员拷到新文件 `dest`，边拷边核对大小和 SHA-256；先写 `dest.partial`，通过后才改名 |
| `package.extract_all(directory)` | 把清单和全部成员校验后拷进新的或空的目录 |
| `package.scene_id()` | 场景标识，2.7 |
| `package.import_args()` | 导入参数：`{"title": scene.name, "up": "z", "scale": 1.0}`（`scale` 是每个单位多少米） |
| `package.summary()` | 摘要，与命令行输出相同 |
| `package.close()` | 关闭；也可以用 `with` |

```python
from fly2twin_scenepkg import PackageError, open_package

try:
    with open_package(path) as package:
        package.verify()                                  # 整包读一遍算 SHA-256；549 MB 的包在内存盘上约 0.5 s
        args = package.import_args()
        for warning in package.manifest['warnings']:      # scale_assumed、up_uncertain
            show_to_user(warning['message'])
        with package.open('gaussians.ply') as stream:     # 不解压，边读边导入
            import_gaussians(args['title'], stream, package.size('gaussians.ply'), up=args['up'], scale=args['scale'])
except PackageError as error:
    show_error(error.code, error.message)
```

导入步骤自己也会把文件读一遍并算哈希时，可以用 `verify(hashes=False)` 先做结构检查，再把自己算出的 SHA-256 和 `manifest['files']['gaussians.ply']['sha256']` 比对，省掉一遍读。

### 3.3 命令行

```bash
python3 reader.py info PACKAGE            # 清单摘要，只检查结构，不算哈希
python3 reader.py verify PACKAGE          # 全部检查，含每个成员的 SHA-256
python3 reader.py extract PACKAGE DIR     # 校验后解压到新的或空的目录
```

每条命令输出一个 JSON 对象。成功时 `ok: true`，并带 `scene_id`、`name`、`gaussians`、`sh_degree`、`cameras`、`scale_measured`、`up_reliable`、`warnings`、`import_args`、`bytes`、`notes`；失败时是 `{"ok": false, "code": …, "message": …}`。退出状态 0 合格，1 不合格，2 用法错误。

### 3.4 错误代码

| `code` | 含义 |
| --- | --- |
| `not_found` | 路径不存在 |
| `not_a_package` | 不是 ZIP 也不是目录，或者没有 `manifest.json` |
| `bad_container` | 成员名不合规或重复、加密、压缩方法不支持、成员读不出来（含 CRC 错） |
| `bad_manifest` | 清单不是合法 JSON，或字段缺失、类型或取值不对 |
| `unsupported_version` | 主版本不是 1 |
| `missing_member` | 清单列出的成员不在包里 |
| `size_mismatch` | 成员大小和清单不符 |
| `hash_mismatch` | 成员的 SHA-256 和清单不符 |
| `bad_gaussians` | `gaussians.ply` 不符合 2.4，或个数、阶数和清单不符 |
| `bad_cameras` | `cameras.json` 不符合 2.5，或个数和清单不符 |
| `bad_cloud` | `cloud.ply` 不符合 2.6，或点数和清单不符 |
| `bad_thumbnail` | `thumbnail.jpg` 不是 JPEG |
| `io_error` | 仅命令行：读写文件时的系统错误 |
| `build_failed` | 仅 `recon package build`：导出不能打包（如单位不是米、文件缺失、空间不够） |

### 3.5 接入方的验收清单

1. 用 `verify()` 校验，不合格的包不导入，把 `code` 和 `message` 给用户看。
2. 按 +Z 朝上、`scale` 为 1（米）导入，不要再自动判断朝上的轴：包已经转好，自动判断只会引入误差。
3. `scale.measured` 为 `false` 或 `up.reliable` 为 `false` 时，导入前显示对应警告的 `message`，并允许用户改尺度。
4. 场景名用 `scene.name`，去重用 `scene_id()`。
5. 可选：`initial_view` 作为起始视角；`cameras.json` 的相机中心作为出生点和路线的候选（采集设备到过那里，中心正下方就是地面）；`bounds` 作为可漫游范围；`cloud.ply` 作为碰撞和几何参照。

## 4. 已验证与未验证

已验证（2026-12-21，开发机）：

- 读包模块在 Python 3.8、3.10 和 3.12 上通过测试，命令行在隔离模式（`python -I`，不加载仓库代码）下可用。
- 无人机激光惯导的办公室场景（143 万个高斯）：包里的 `gaussians.ply` 与导出逐字节相同，`scene_id` 与同一份 PLY 直接导入某仿真器时得到的场景标识一致。
- 两个手机视频场景分别旋转 94.8° 和 101.6° 后，从 66 个训练机位渲染（640×360），和原导出逐像素比：每个视角的平均差不超过 0.007 个灰度级（按 0–255 计），两张渲染图互比的 PSNR 不低于 64.2 dB（这不是和照片比的质量指标）；有两个视角各有一块约 430 个像素，最大差 4.3 和 8.8 个灰度级。用 float64 参照分解（先在 float64 里把高斯变到相机坐标、算好颜色，再交给 gsplat）：这两块都来自转正后坐标系里 gsplat 的 float32 运算；包的内容本身和原导出相比，每个视角最多 14 个像素差超过 1 个灰度级，PSNR 不低于 82.7 dB，来自转正后的坐标按 float32 存储的舍入。原坐标系里的渲染也有同类误差，见[避坑文档](PITFALLS.md)第 9 条。
- 一个按六个轴自动判断朝上方向的导入器，对旋转后的两个包都判为 +Z，对原导出都判为 −Y；而原导出的真实上方向和 −Y 差 5.9° 和 11.6°，按 −Y 导入地面是斜的。
- 测试覆盖：球谐旋转后每个视角颜色不变、损坏的包被拒并给出对应代码、`recon run --package --events` 的事件顺序（流水线用替身）、流水线在合成数据上跑前两个阶段时的进度事件。
- 接入一个仿真器的场景导入：无人机办公室场景的同一份高斯此前已导入成功。手机视频的茶水间场景，该仿真器从高斯生成碰撞网格后没有找到出生点（它要求半径 0.5 m 内的地面起伏小于 4.5 cm、上方 2.1 m 净空）。原因有两层：按步速假设尺度大了约 7 倍；按相机离地约 1.4 m 把尺度改正后，相机正下方生成的地面仍不平，倾斜角中位数 17.6°。上方向没有问题：倾斜最小的 10% 在 2.3° 以内。手机视频场景要接入物理仿真，尺度和地面都要另外处理。

未验证：

- 在完整的一次 `recon run --package` 里出包（只分别验证了打包和进度事件）。
- 超过 4 GiB 的包（ZIP64）。
- 在仿真器里用包导入的场景实际飞行。
