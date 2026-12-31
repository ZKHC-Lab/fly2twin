# 飞境三维工作台

在仓库根目录运行三维工作台，可以从同一机位对照点云、三维高斯（3DGS）、有界平面片和三角网格，也可以把镜头转到问题位置，交给另一个人或 AI 查看。人和 AI 共用同一个可见的标签页，鼠标接管时会停下正在执行的镜头运动。工具只读输入；不会取帧、改尺度、重训或补出未观测区域。普通使用需要 Python 3.8 及以上和支持 WebGL2 的现代浏览器，不需要联网。Node.js 只在跑测试时用，测试版本为 22.23.2。

相关说明：[点云输入、配置和独立点云页](POINTCLOUD.md) · [帧来源与筛选](PROVENANCE.md)。

## 打开与操作

```bash
# 在仓库根运行。--compare 且只有一个同时包含点云和高斯的导出时，打开同机位的两种表示。
python3 -m viewer open /path/to/export --compare --ready-file /tmp/my-scene.json
# 也接受多个导出、RGB PLY、旧点云配置，或其中的组合
python3 -m viewer open /path/to/a.ply /path/to/b.ply --compare
python3 -m viewer inspect /path/to/export --json
# 一个解压后的表面包：默认左侧有界平面片，右侧实际三角网格
python3 -m viewer open /path/to/unpacked-surface --compare
# 只看三角网格
python3 -m viewer open /path/to/surface.ply
```

`open` 默认打开可见浏览器；找到 Edge/Chromium 时使用独立配置，找不到时调用系统默认浏览器，服务在前台运行，Ctrl+C 结束。`inspect` 不启动浏览器。只想验证目录用 `inspect`，不要为 AI 另起一个无头浏览器。纯静态演示用 `python3 -m viewer.tools.demo /path/to/export`，不提供点云帧来源服务或 AI 控制。独立配置放在 `~/.cache/drone3d-studio/profiles/`，关闭工作台时删除；被强制结束时留下的，下次打开时补清（Windows 上只在正常关闭时清）。

- 每栏用表头选场景和表示方式；点 A/B 可以选操作侧。相机联动同步位置、注视点、滚转和投影，不只是同步鼠标位移。有真实采集内参时保留原主点和画幅，多出来的区域留黑。不同导出的坐标系未声明相同时默认不联动；手动联动不会替你配准几何。
- “检查面板”可改密度、点大小、颜色、查原图、切高斯画质、保存或恢复视图。点云默认显示全量；原始帧、时间组或原图未提供时显示未知，不推测。独立的“联动筛选”不影响相机。
- “路径点与播放”打开轨迹工作台，可选采集机位、平行偏离、环绕、探索或自定义公式，也可以逐个把当前相机加入关键帧。拖动视口会中止播放，避免镜头和人争抢。
- 点云服务沿用[来源与筛选约定](PROVENANCE.md)。高斯输入使用导出目录的 `scene.json` 和 `preferred_model.path`；不能拿只有直流颜色（DC）的预览文件冒充保留球谐系数的训练结果。

## 大场景定位与路径点

1. 点“场景全览”从斜上方看模型和轨迹，自动进入环绕模式。左拖旋转、右拖或 Shift 拖平移、滚轮缩放。“返回原视角”恢复全览之前的镜头。范围按导出边界和训练机位估计，不包含所有远处高斯。**全览只用来定位**：俯视时可能看到漂浮、背景和遮挡，不是俯拍实景。
2. 完整场景在点云与高斯两种表示下都能点“显示采集点”。首绿尾红，悬停显示原帧号，单击恢复机位与朝向。有独立轨迹文件时保留原轨迹，不把只有位置的数据当作有朝向的相机。裸点云没有采集位姿时不能跳机位。点云开启来源拾取时优先查来源。
3. 高斯“漫游”左拖原地转头，滚轮沿视线移动。“回到采集机位”恢复最近训练相机的原始位置、朝向和标定投影。底栏显示最近机位的距离与旋转差，必须有**同一机位**同时满足导出文件的两项建议限制，才算在范围内。偏离只提示，不阻止观察；它不是像素级质量或安全判断。“限制在采集附近”才会限制移动。
4. 在“路径点与播放”的俯视图上点青色机位，或输入从 1 开始的序号再定位。确认画面后点“＋采集点 … 加入路径”，也可自由调整相机后点“＋当前视角”。金色是自制路径，白色是当前镜头；从两个点开始可播放。图上滚轮可放大密集区，“全图”只复位小地图。列表可跳转、替换、改到达时间或移除，清空后可恢复。用下载 JSON 保存到磁盘；恢复视图和恢复路径不是同一操作。

配置中有 `scene` 的方法可设 `opening_frame`（已有训练帧号，不是列表序号），只替换本次工作台的开场和重置机位，不改导出或模型。也可用[离线复核](../../recon/docs/REVIEW.md)产生建议开场。控制命令 `display` 可传 `{"viewpoint":"overview"}`、`{"viewpoint":"previous"}`、`{"viewpoint":"nearest"}`，高斯另可传 `{"navigation":"orbit"}` 或 `{"navigation":"walk"}`。

## 有界平面片和三角网格

输入解压后的 v3 表面包目录。工作台只解析固定的四个数据文件，不执行包中代码。`inspect` 检查清单、相机、数组头和长度，不校验整个数据文件的 SHA-256；打开视口时浏览器再检查数值、面数和索引。不要把 `inspect` 当作下载完整性校验。

| 文件 | 约定 |
|---|---|
| `manifest.json` | `version: 3`、`units: m`、`camera: OpenCV C2W, integer pixel centres`，含 `K`、`resolution`（宽、高）、`mesh_vertices`、`mesh_faces`、`patch_count`、`queries` 和 `route_count`。世界坐标 +Z 向上。 |
| `poses.npz` | 仅 `c2w`（N×4×4，浮点刚体矩阵）和 `frame`（N 个整数）。至多 8,192 个查询机位，非训练轨迹。 |
| `patches.npy` | 小端 FP32、C 顺序 N×22。每片为中心、两条切向量、不透明度 logit、底色 RGB、每个世界轴的方向颜色 RGB。 |
| `surface.ply` | 二进制小端，顶点为 float XYZ，可带 uchar RGB，三角面为 `property list uchar int vertex_indices`。裸网格按 +Z 向上显示，不假设单位或标定。 |

左键拖动旋转，右键或 Shift 拖动平移，滚轮缩放。检查面板可跳到指定查询机位。轨迹工作台可以导入同一场景的 `viewer-tour/v1`，两栏同步播放、暂停和定位。没有采集轨迹的包不会把不相邻的查询照片连起来当采集路线。

彩色视口按中心深度排序，绘制带透视校正的平面片，在单位圆内按 `min(sigmoid(logit),0.9995) × (1-u²-v²)²` 用预乘颜色从远到近混合；网格视口只画实际三角形，有 RGB 显示顶点色，否则按法线作双面灰白着色。两者近裁均为 0.06 场景单位。颜色视口不等于给网格贴了纹理。表面视口的单个网格或面片文件不能超过 512 MiB；颜色视口需要浮点颜色缓冲。可在 `state` 的 `sides.<side>.renderer.device` 查看实际设备和混合精度。浏览器光栅覆盖、数值精度和合成顺序与离线 CUDA 实现有差异，浏览器截图不用作训练质量评分。

## AI 与人共享一个实际页面

下列命令在**第二个终端**运行，不会打开新窗口。`gesture.duration` 的单位是毫秒：

```bash
S=/tmp/my-scene.json
python3 -m viewer ctl --session "$S" state
python3 -m viewer ctl --session "$S" gesture --args '{"side":"left","kind":"rotate","dx":45,"dy":0,"duration":400}'
python3 -m viewer ctl --session "$S" events --args '{"since":0}'
python3 -m viewer watch --session "$S" --timeout 30
python3 -m viewer snapshot --session "$S" --out /tmp/view.png
```

`state` 的 `pageId` 标识实际页面，`sides` 是正在显示的内容。`events` 返回有序的 `seq/actor/action/side/detail`，`actor` 区分人、AI、工作台；将返回的 `since` 用作下一次游标。只保留最近 256 条，过老的游标会标 `truncated`，连续拖动按节流记录，包含停止时的相机。刷新是一个新的页面。命令执行成功以取走命令的同一个页面回执为准；标签页隐藏时拒绝控制，不会在另一个标签代办。系统无法判断浏览器是否被桌面上的其他程序遮住。AI 只有在读取、订阅或抓图时才能观察，不会自动直播桌面。

操作开始时，视口上显示提示：人工输入为绿色，AI 动作为琥珀色，净屏时也可见。动作订阅者从 `events` / `watch` 接收 `action=operation-start`，含操作者、视口和动作说明；连续拖动合并提示，不把只读轮询当作有人抢镜头。

`snapshot` 保存实际视口画布（含左右标识及已打开的来源原图）和旁边的同名 `.png.json` 状态，不是操作系统截图。工具不读取其他应用、标签或窗口。保存后的 `view` 可传给 `camera` 复现机位；路径文档另用 `tour-get/tour-set`。两侧表示可自由选：

```bash
python3 -m viewer ctl --session "$S" select --args '{"side":"right","representation":"gaussian"}'
python3 -m viewer ctl --session "$S" sync --args '{"camera":false,"filters":true}'
python3 -m viewer ctl --session "$S" gesture --args '{"side":"right","kind":"zoom","dy":-100}'
# 表面包的两个视口：queryIndex 是从 0 开始的独立查询序号，不是原始帧号
python3 -m viewer ctl --session "$S" select --args '{"side":"left","representation":"plane"}'
python3 -m viewer ctl --session "$S" select --args '{"side":"right","representation":"mesh"}'
python3 -m viewer ctl --session "$S" display --args '{"side":"left","queryIndex":0}'
```

## 数学表达式与定时关键帧

公式中的 `t` 从 0 到 1，三角函数用弧度；外部 `duration`、关键帧时间和 `tour-seek` 都用**秒**。位置与目标均为显示坐标系（+Y 向上），单位沿用输入；只有输入声明米制时才是米。示例以 `(0,1.2,0)` 为注视点，水平半径 2，绕一周用 8 秒。实际场景请选择合适的中心，或从面板的“当前镜头”模板开始。

```bash
python3 -m viewer ctl --session "$S" tour-generate --args '{"kind":"formula","duration":8,"samples":121,"formula":{"eye":["r*cos(2*pi*t)","1.6","r*sin(2*pi*t)"],"target":["0","1.2","0"],"parameters":{"r":2}}}'
python3 -m viewer ctl --session "$S" tour-play
python3 -m viewer ctl --session "$S" tour-pause
python3 -m viewer ctl --session "$S" tour-seek --args '{"t":4}'
python3 -m viewer ctl --session "$S" tour-get --out /tmp/path.json
python3 -m viewer ctl --session "$S" tour-set --args-file /tmp/path.json
```

也可直接给 `tour-set` 下列结构。`eye` 是相机所在位置，`target` 是看向的点，`up` 决定画面上方。两帧之间平滑插值朝向；给定同一文档，可按秒直接定位或重放。真实标定视图保留 `{ "kind":"calibrated", "K":[…], "resolution":[宽,高] }`，不要替换成估算视场角。

```json
{
  "schema":"viewer-tour/v1", "space":"display-y-up", "kind":"keyframes", "duration":3,
  "keyframes":[
    {"t":0,"camera":{"eye":[0,1,2],"target":[0,1,0],"up":[0,1,0],"projection":{"kind":"perspective","fovY":52}}},
    {"t":3,"camera":{"eye":[1,1,2],"target":[0,1,0],"up":[0,1,0],"projection":{"kind":"perspective","fovY":52}}}
  ]
}
```

“采集”用实际训练机位；无采集位姿时拒绝生成，不用自动路径代替。“偏离”和“探索”检查的是重建在其他视角长什么样，不代表相机真的到过那里，也不做碰撞检查。距最近采集机位的数值只说明**位置相差多远**，不能判定哪个物体被拍过或几何是否正确。

## 安全

- 服务只监听本机回环地址，读数据不要求控制令牌，同机其他进程也可访问。
- 会话文件含完整网址和控制令牌，在 Linux 上创建时即仅本人可读。不要分享会话文件。ready 文件和标准输出只列无令牌网址与会话文件位置。
- `--no-browser` 会在标准错误另打印一行手动打开的网址；这行含控制令牌，不要分享或写入共享日志。
- 只打开可信的配置和来源标签；原图必须位于[许可目录](PROVENANCE.md)内。
- 非 Windows 系统用独立浏览器启动时会设置 Linux 的 NVIDIA 独显环境变量，并传 `--use-angle=gl-egl`。`--browser` 可指定浏览器，但没有关闭这些参数的开关；无法渲染时用 `--no-browser`，在自己的浏览器中手动打开完整网址。

## 显存和已知限制

- 两份资产并排时显存是两份之和。8 GB 显卡上并排显示过 127 万和 201 万个高斯的两个场景，更大的没有试过。显存紧张时先单栏，再手动切换画质或点云预览。
- 来源筛选和打开原图只在带标签的小夹具（8 个点、2 个窗口）上验证过，没有在带逐点帧来源的真实导出上验证过。
- 可见浏览器验收只在 Linux 上的 Edge 和 NVIDIA 独显上做过，未在 Jetson NX、Windows 或 macOS 上验证。
- 控制通道限制单条命令和回执的大小，但没有全局并发数和总字节上限。示例时间戳用于说明纳秒精度。

## 测试

```bash
python3 -m unittest discover -s viewer/studio/tests -p 'test_*.py'
node --test viewer/studio/tests/test_*.mjs viewer/tests/test_*.mjs
```

这两组测试不开浏览器。有头验收要另外手动跑，它会在桌面上打开一个浏览器窗口：

```bash
npm install --prefix viewer/tools
node viewer/studio/tests/check_studio.cjs --scene /path/to/export --out /tmp/studio-test
# v3 表面包、同一坐标系的轨迹文件、尚不存在的输出目录
node viewer/studio/tests/check_surface.cjs /path/to/unpacked-surface /path/to/tour.json /tmp/surface-test
```

有头验收启动自己的本机服务和浏览器，用实际鼠标及 CLI 交叉检查同一页面、左右机位、筛选、截图、路径和人工接管。`--scene fixture` 只验证点云，不能替代真实 3DGS 验收。
