# 点云输入、配置和独立点云页

日常看结果用[三维工作台](README.md)（`python3 -m viewer open`）。工作台的点云一侧由本目录的 `serve.py` 提供，所以这里的 PLY 格式、多结果配置和轨迹格式对工作台同样适用。`serve.py` 也能单独运行，打开只有点云的独立页面，供已有脚本继续使用；本页后半讲这个独立页面。

独立页面默认显示输入 PLY 中的全部点。多个结果并排显示，左右两侧可以独立选择方法，视角同步默认开启。浏览器按块读取文件，保留 RGB、窗口编号和原有几何，只负责显示。帧来源、窗口与帧联合筛选、时间组、双侧同步和原图定位的接口见[帧来源与筛选说明](PROVENANCE.md)。

## 单独运行 serve.py

查看一个或多个新结果：

```bash
python3 viewer/studio/serve.py \
  --ply /绝对路径/A.ply /绝对路径/B.ply \
  --label 'A 基线' --label 'B 对照' \
  --no-browser
```

命令在终端前台持续运行。首行输出 JSON。读取 `url` 后，在浏览器打开该网址。`pid` 是本次查看服务的进程号。可以放在后台保留该服务，结束查看时停止该进程即可。

`--port 0` 是默认值。系统自动分配空闲端口。每次调用可以启动独立服务。

`--ready-file /tmp/my_pointcloud_viewer.json` 可将网址和进程号写入指定文件。文件内容代表启动时的信息。

`--single` 打开单视图。只有一个输入文件时自动使用单视图。

工具不带默认配置。查看结果需要给出 `--ply`（直接列 PLY 文件）或 `--config`（JSON 配置），两者都不给会报错。

## 配置多个结果

将配置保存为 JSON。再使用 `--config /绝对路径/compare.json` 启动。

```json
{
  "title": "本次实验对照",
  "default": "baseline",
  "up_axis": "z",
  "methods": [
    {
      "id": "baseline",
      "title": "A 基线",
      "description": "本次结果的生成方法。",
      "ply": "../results/A.ply",
      "filter_note": "输入已执行 P20 过滤",
      "window_id": 1
    },
    {
      "id": "candidate",
      "title": "B 对照",
      "ply": "../results/B.ply"
    }
  ]
}
```

配置中的相对路径以 JSON 文件所在目录为基准。`--ply` 的相对路径以启动命令的当前目录为基准。`id` 必须唯一。名称可以使用中文。

`window_id` 只用于输入缺少窗口编号时。输入已有编号时保留原值。命令行直接传入多个缺少编号的文件时，编号依次为 1、2、3。

`up_axis` 默认是 `z`。显示坐标使用 `(X, Z, −Y)`。`y` 表示保持输入坐标。`--up-axis y` 可以覆盖配置。

`bounds_yup` 是可选的显示范围，格式为 `[[xmin,ymin,zmin],[xmax,ymax,zmax]]`。所有结果均提供此字段时，工具使用各范围的并集作为统一初始视角。缺少范围时，工具在首个结果加载后自动适配。范围只控制相机视角。

## 查看操作

- 并排页面的左右下拉框分别选择结果，同一份配置可以对比不同组合。
- “同步视角”同时控制两侧旋转、平移和缩放。关闭后可以独立查看。
- 顶部密度、颜色和点大小同时应用到左右两侧。
- “来源筛选”打开对应侧的控制面板，可以按窗口显示或隐藏点。
- “单独打开”将该侧结果打开为单视图。
- 默认显示完整点云。状态栏显示实际载入点数。
- “快速预览”按输入顺序等间隔抽样。默认上限为 200 万点。使用 `--preview-points 500000` 可调整上限。
- 预览在读取时生成。服务器不保存预览文件。
- “窗口着色”区分点的窗口来源。窗口复选框控制可见性。
- 左键旋转。右键平移。滚轮缩放。方向键切换结果。
- 切换结果会保留视角、点大小和窗口可见性。当前结果的显存缓冲区持续保留。退出的结果进入有容量上限的缓存。
- “当前结果完整范围”将视角适配到所有已加载点。

并排网址支持 `/compare.html?left=baseline&right=candidate` 指定组合。单视图网址支持 `/?method=baseline` 指定结果。追加 `&density=preview` 可以直接以预览模式启动。

完整密度表示显示输入文件中的全部点。输入文件已有的 P20 过滤或其他处理会保留。查看器不补点、不配准、不修改尺度。

## 输入格式与依赖

服务只依赖 Python 3 标准库。浏览器需要 WebGL2。页面资源随工具提供，运行时使用本地文件。

支持只含 `vertex` 元素的 `binary_little_endian 1.0` PLY。按属性名读取，列顺序不限，可带其他受支持的标量列。传给页面的布局如下：

```text
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property uchar window_id
```

最后一项可省略。XYZ 使用 float32。RGB 使用 0–255 的 sRGB 字节。坐标需要为有限数。工具对其他格式给出明确错误。

与上表完全一致的 16 字节点格式在完整模式下直接传输原文件。缺少 `window_id` 的 15 字节点格式会补齐编号。XYZ 和 RGB 字节保持原值。

3539 万点的 GPU 顶点缓冲区约占 540 MiB。两侧各显示一份时，缓冲区合计约 1080 MiB。默认每侧额外缓存最多 640 MiB 的已退出结果。两侧各缓存一组 3539 万点结果时，当前结果与缓存的顶点缓冲区合计约 2160 MiB。浏览器还需要图形上下文和渲染资源。显存分配失败时先释放已退出结果的缓存，再重试上传。窗口静止时停止动画帧循环。

## 加载优化与最近结果缓存

后台线程读取 PLY、检查坐标并计算范围。主页面接收可转移缓冲区，再上传到 GPU。处理过程保留原始 16 字节点记录和点的顺序。

加载期间自动重绘最多每秒两次。进度文字仍按批次更新。加载完成后立即绘制完整结果。拖动、缩放和窗口显隐会立即请求重绘。静止画面停止动画帧循环。

渲染器复用 VAO 中的顶点属性配置。相机同步消息在动画帧内合并。拖动结束会立即发送最终相机参数。

缓存保存已退出结果的 GPU 缓冲区。默认每侧上限为 640 MiB。容量不足时淘汰最早退出的结果。当前正在显示的结果单独计入显存。

```bash
python3 viewer/studio/serve.py \
  --ply /绝对路径/A.ply /绝对路径/B.ply --cache-mib 640 --no-browser
```

`--cache-mib 0` 关闭最近结果缓存。“释放缓存”按钮同时清理左右两侧的已退出结果。单视图也有对应按钮。当前结果保持显示。

每次切换会通过 HEAD 请求检查源文件版本。版本包含 inode、文件长度、修改时间和状态变更时间。源文件变化会使旧缓存失效。文件头或点数变化时需要重启服务。缓存只保留在当前页面中，刷新页面会释放缓存。

缓存命中时，工具跳过文件正文读取、坐标检查和 GPU 上传。第一次打开一个结果仍需读取完整文件。首次加载与缓存回切的耗时应分别比较。

## 核查与自动化

```bash
python3 viewer/studio/serve.py \
  --config /绝对路径/compare.json --check
```

`--check` 核查头部、点数和文件长度。存在来源标签时，还会检查 SHA-256、区间覆盖和窗口编号。该检查会输出可供页面使用的 JSON 目录。`GET /api/catalog` 提供相同的运行目录。

浏览器的 `window.viewerState` 提供 `ready`、`points`、`expectedPoints`、`sourcePoints`、`windowCounts`、`mode` 和 `loadSeconds`。`ready=true` 且 `points=expectedPoints` 表示所选密度已经加载完成。新增字段 `cacheHit` 表示缓存命中，`cachedGpuBytes` 表示已退出结果的缓存字节数，`cacheLimitBytes` 表示容量上限。`metrics` 记录后台扫描耗时、上传耗时和加载期间的绘制次数。加载失败时该对象提供 `error`。状态栏元素 `#status` 的 `data-viewer-state` 属性同步保存该 JSON，供使用隔离执行环境的浏览器工具读取。

`loadSeconds` 统计从选择结果到数据和 GPU 缓冲区就绪的时间。该值不包含随后一帧的 GPU 绘制与屏幕呈现。画布的 `data-render-state` 记录已提交绘制的点数和帧计数。

并排页面的 `body[data-viewer-state]` 属性汇总 `left`、`right` 两侧状态。每侧画布的 `data-camera` 属性记录相机参数，可用于核查同步结果。

服务只监听 `127.0.0.1`。HTTP 只提供工具页面、登记的点云、来源标签、关联原图和轨迹（`GET /cloud/<id>/trajectory.json`）。修改配置后重启对应服务。

工具入口是 `serve.py`。页面代码位于 `web/`。

运行验证：

```bash
node --test viewer/studio/tests/test_core.mjs
python3 viewer/studio/tests/test_server.py
node viewer/studio/tests/verify_ply.mjs /绝对路径/full.ply
```

最后一条命令对实际 PLY 的原始点记录和后台处理后的点记录计算 SHA-256。两者相同表示点数据和顺序逐字节一致。

## 重建轨迹叠加

在 `--config` 的每个 method 中加入 `"trajectory": "trajectory.json"`。路径相对配置文件；无此字段的旧配置继续只显示点云。轨迹 JSON 格式：

```json
{
  "label": "G4 重建相机光心",
  "coordinate_system": "ply",
  "tracks": [
    {
      "id": "component_343",
      "label": "定位分量 343",
      "color": "#00e5ff",
      "points": [[0, 0, 0], [1, 0.5, 0]],
      "frame_ids": [342, 343]
    }
  ]
}
```

`points` 必须与对应 **输入 PLY** 使用同一坐标系、尺度和全局放置。工具不求对齐、不改相机位姿。`up_axis=z` 时点云和轨迹同时映射为 `(X,Z,-Y)`；`up_axis=y` 两者均保持原坐标。已经翻转过的点云必须同时提供已翻转轨迹并设 `y`，不可再翻一次。

每个 track 至少一个有限 XYZ 点；不同 track **不连线**。分量边界由数据导出者提供，工具不会根据距离猜测。`id` 是唯一非空字符串，独立于 PLY 的 uint8 窗口标签，不受 255 限制。`frame_ids` 可省略；若提供，须与点一一对应，为整数或字符串。`color` 可省略，默认青色 `#00e5ff`；可在 JSON 中指定醒目的 `#RRGGBB`。每段绿色圆点为起点、红色圆点为终点；单点或重合首尾时红点覆盖绿点。

轨迹默认开启，单页侧栏和并排页顶栏均有“显示轨迹”开关；`?trajectory=0` 可默认隐藏。每侧设置仍可单独开关。轨迹是**穿透点云的示意叠加**，不会被表面遮挡，不表示光心从当前视角实际可见。轨迹和 RGB 点云共用相机矩阵，不受窗口/帧/时间组筛选影响。浏览器根据设备能力绘制 1–3 像素线宽。

轨迹会在服务启动和 `--check` 时验证；启动后文件改变会返回 HTTP 409，需重启服务。服务只公开配置登记的轨迹。目录的 `trajectory_counts` 和页面的 `window.viewerState.trajectory` 提供点数、连线段数和 track 数；后者还包含 `available`、`enabled`、各段 `trackCounts`、`displayAxis`。这些字段同步暴露在单页 `#status[data-viewer-state]`、`#trajectoryInfo[data-trajectory-state]`、绘制后的 `canvas[data-render-state]` 及并排页 `body[data-viewer-state]`，可核验开关前后计数和绘制状态。连线段数为各 track 的 `点数−1` 之和。

回归命令（只用标准 Python 和 Node）：

```bash
node --test viewer/studio/tests/test_core.mjs viewer/studio/tests/test_sources.mjs viewer/studio/tests/test_trajectory.mjs
python3 -m unittest discover -s viewer/studio/tests -p 'test_*.py'
```

目录 `native_window_ids` 表示输入 PLY 本来是否带有窗口编号。15 字节 PLY 补入的显示分组编号不代表真实窗口数；没有原生编号也没有来源 sidecar 时，页面显示“窗口编号未提供”，状态 `windowLabelsAvailable=false`、`windows=null`、`windowCounts=null`。

没有真实窗口编号时，来源同步和方法切换会清除窗口隐藏条件，绘制计划也会再次忽略这些条件；补号默认从 1 起；即使配置补号为 `W0`，也不会导致整图被隐藏。该侧“窗口着色”按钮禁用；并排页发送窗口着色时，该侧实际继续显示 RGB。`effectiveColorMode` 在页面状态与绘制状态中记录实际使用的颜色模式（0 为 RGB）。
