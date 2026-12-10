# 帧来源与筛选接口

## 用法

来源标签不进 PLY，单独存成 JSON，并通过配置里的 `provenance` 字段或独立点云服务的 `--provenance` 参数与点云配对。工具本身不带任何标签数据，字段约定见下文“JSON 数据约定”。

新结果在配置的方法对象中增加 `"provenance": "../results/A.sources.json"`。相对路径以配置文件为基准。

独立点云服务可逐个指定标签（这些参数不属于 `viewer open`）：

```bash
python3 viewer/studio/serve.py \
  --ply /绝对路径/A.ply /绝对路径/B.ply \
  --provenance /绝对路径/A.sources.json --provenance /绝对路径/B.sources.json \
  --no-browser
```

没有标签的文件用 `--provenance -` 占位。服务只读显式指定的标签；`--no-provenance` 忽略这些标签。旧 PLY 保留 RGB 显示和窗口筛选。帧信息显示“未知”。

## 查看操作

“来源筛选”打开对应侧的面板。窗口、原始帧范围和时间组共同决定可见点。

- 原始帧范围包含起点和终点。终点留空表示全部后续帧。
- 时间组在每个窗口内从原始帧 0 开始划分。每组 10 帧时，组 0 为 0—9，组 1 为 10—19。
- 时间组可以多选。全选组保留帧范围和窗口条件。清空组隐藏所有已标注帧。
- RGB、窗口色、时间组色可以切换。时间组颜色在不同窗口和不同方法中采用同一编号规则。
- “同步来源筛选”默认开启。它同步窗口显隐、帧范围、组大小和组选项。关闭后两侧独立筛选。
- 两侧方法可以独立切换。来源筛选和相机同步分别控制。
- “重置筛选”恢复全部窗口、全部帧和全部时间组。
- “点选来源”开启后，单击点云显示窗口号、原始帧号和模型输入帧号。Alt＋单击也能点选。拖动继续控制视角。
- 来源卡片显示纳秒时间戳。已有原图时，卡片提供“打开原始 RGB”入口。

载入点数表示当前 GPU 中的点数。筛选可见点数表示通过来源条件的点数。这个计数包括被其他表面遮挡的点，也包括视野外的点。

完整模式保留全部符合条件的输入点。快速预览保留原有等间隔抽样规则，界面标明抽样步长。预览来源按原文件点序恢复。两种模式共用同一份标签。

点选读取点击处最前面的点。工具在点击附近 9×9 个绘制像素内查找最近的有效像素。查看被遮挡的重复表面时，可以先隐藏前面的窗口或帧组，再次点选。

## JSON 数据约定

标签采用连续点序区间。每条 `run` 表示一段连续点拥有相同窗口号和原始帧号。点来自混合顺序时，可将区间缩短到单点。按帧连续导出可以显著缩小标签。

```json
{
  "schema": "pointcloud-provenance/v1",
  "point_count": 5,
  "pointcloud_sha256": "填写完整 PLY 文件的 64 位十六进制 SHA-256",
  "frame_index_meaning": "窗口内原始帧编号，从 0 开始",
  "runs": [[0, 3, 13, 0], [3, 2, 13, 1]],
  "windows": {
    "13": {
      "original_frames": 2,
      "model_frames": 22,
      "excluded_prefix": 20,
      "shared_prefix": {"window_id": 12, "frame_start": 80, "frame_end": 99}
    }
  },
  "frames": [
    {"window_id": 13, "frame_id": 0, "model_input_index": 20,
     "timestamp_ns": "1788943476010485172", "rgb_path": "images/frame_000000.png"},
    {"window_id": 13, "frame_id": 1, "model_input_index": 21}
  ]
}
```

`run` 的四项依次是 `[start, count, window_id, frame_id]`。`start` 是原始完整 PLY 中从 0 开始的点序。所有区间按点序排列，并连续覆盖 `point_count` 个点。区间禁止空缺、重叠或零长度。

`pointcloud_sha256` 对完整 PLY 文件计算，包含头部。XYZ、RGB 和点序保留原值。标签单独存储。

`original_frames` 描述当前窗口的原始帧数。`excluded_prefix` 描述送入模型的共享前缀长度。`model_input_index` 等于 `frame_id + excluded_prefix`。共享前缀来源可在 `shared_prefix` 中记录。

`frames` 包含区间引用的每个窗口和帧。零点帧也可登记。`timestamp_ns` 使用十进制字符串，保留纳秒精度。`rgb_path` 是可选字段，相对路径以标签 JSON 所在目录为基准。PNG、JPEG、WebP 原图可直接关联。

服务器启动时检查点数、SHA-256、连续覆盖、窗口编号和帧目录。服务器还核对每段区间内 PLY 自带的 `window_id`。没有窗口列的 PLY 使用配置中的补齐窗口号。

服务器将检查结果按点云和标签文件版本缓存。每次加载和缓存回切检查版本。版本变化时重新校验。标签不匹配返回 409，界面提示核查。`--check` 也会执行来源验证。

完整文件 SHA-256 绑定点云和标签。原始帧归属由导出程序提供。服务器的文件校验不能代替导出程序记录真实帧来源。

## 接口与性能

目录中带标签的方法提供 `provenance` URL。`GET /cloud/<id>/sources.json` 返回标签和帧目录。服务器将本地图片路径转换为 `/image/<id>/<window>/<frame>`。配置和来源标签按可信输入处理。HTTP 只开放登记过的图片；登记和读取时均核对真实路径，默认只允许标签 JSON 或点云文件所在目录及其子目录。独立服务可重复传 `--image-dir DIR`（相对当前目录）；配置文件可用顶层 `"image_dirs": ["../frames"]`（相对配置目录）许可其他图片目录。

PLY 和标签接口返回相同的 `X-Pointcloud-Revision`。该版本同时包含点云和标签的状态。标签变化也会使旧 GPU 缓存失效。

`window.viewerState` 增加以下字段。并排页的 `body[data-viewer-state]` 也包含这些字段。

| 字段 | 含义 |
| --- | --- |
| `loadedPoints` | 当前载入点数 |
| `visiblePoints` | 通过来源筛选的点数 |
| `provenanceAvailable` | 当前结果是否有经过校验的帧标签 |
| `sampleStride` | 原文件抽样步长。完整模式为 1 |
| `filters` | `from`、`to`、`groupSize`、`groups`、`hiddenWindows` |
| `frameIndexMeaning` | 原始帧编号的含义 |

`groups=null` 表示全部时间组。`groups=[]` 表示没有选中组。帧标签缺失时，`from`、`to` 和 `groups` 保留为待应用状态。当前旧 PLY 只应用窗口条件。

`#picked[data-source]` 记录最近一次点选的原文件点序、窗口、帧和原图 URL。`frame_id=null` 表示帧未知。点击空白时该属性为 `null`。

筛选只改变绘制区间。点云缓冲区保持 16 字节/点。全量 RGB 和窗口色模式会合并相邻区间，保留原有绘制批次。时间组颜色只在组边界切换颜色。工具不增加逐点 GPU 标签。

点选使用复用的 9×9 帧缓冲区。每次单击执行一次可见点 ID 绘制。后台持续运行的逻辑保持为零。原有 Worker、按需重绘、可转移缓冲区和有上限的 GPU 缓存继续使用。
