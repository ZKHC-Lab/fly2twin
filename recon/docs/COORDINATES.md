# 验收轨迹尺度与世界坐标

[check_coordinates](../evaluation/coordinate_check.py) 只评估已经定过尺度的相机轨迹，不改重建、导出或仿真判据。`units=meters` 表示计算时使用的单位，`measured` 是来源记录，二者都不算独立验证。

| 返回字段 | 能说明什么 |
| --- | --- |
| `scale_origin` | 尺度来源：步速假设 `assumed_speed`、高度假设 `assumed_height`、惯性估计 `inertial_estimate`、同步位置辅助 `position_track`，其余 `unknown`。惯性估计回退到步速时按步速记。 |
| `gravity_up_estimate` | [LumaVIO](../poses/luma.py) 内部检查通过的重力反方向，沿用局部重建坐标；未通过或仅凭图像估计时为 `None`。不等于已验证竖直方向，不能定航向和原点。 |
| `scale_verified` | 在所给独立相机中心上，已经应用的尺度通过长度检查。无需世界系锚点。 |
| `world_verified` | 尺度已通过，且从外部锚点求出的同一个刚体变换通过另源的相机位置和朝向检查。通过才返回 `world_frame` 和 `world_from_local`；否则变换为 `None`。 |

## 输入

```python
from recon.evaluation.coordinate_check import check_coordinates

result = check_coordinates(
    cameras, pose_report.get('scale_assumption', {}),
    input_sources=['phone_camera', 'phone_imu'],
    anchors=dict(anchor_poses, source='survey', external=True, world_frame='hall_z_up'),
    checkpoints=dict(test_poses, source='mocap', independent=True, world_frame='hall_z_up'),
)
```

- `cameras` 用位姿阶段的相机字典，含严格递增、无重复的整数 `frame_ids`、`timestamp_ns` 和右手系 `c2w`（N×4×4，相机到局部坐标，平移已换算为米）。外部轨迹同结构，给出**相机**在目标坐标系的位姿，不能直接拿机体位置或姿态代替。帧号和纳秒时戳须逐项精确对应；先完成时钟和外参标定。只有相机中心时，改用 N×3 的 `position_m` 替代 `c2w`，只能验尺度。
- `input_sources` 列出求位姿及尺度用过的全部数据源。`anchors` 是外部锚点，允许同时用其中心定尺度；`checkpoints` 是另源且与锚点不重叠的验证帧，不能参与校准、拟合或挑结果。必须明确声明 `external=True` 和 `independent=True` 才分别认可这两个角色。验证源 `source` 不能和输入或锚点同名（忽略大小写及首尾空白）。同一传感器分段、复制改名或两路共享同一偏差不算独立；调用方负责核实来源、标定与同步，程序不能从坐标值推断这些事实。
- 只验尺度时省略 `anchors`，不要求 `world_frame`。没有外部测量时可省略全部关键字参数，仍能查尺度来源和重力估计。证据不足返回 `scale_rejections`、`world_rejections`，格式、非刚体矩阵或同步错误抛 `ValueError`。

## 判据

1. 事先选定至多 512 个验证帧。对参考长度 ≥2 m 的每一对相机中心计算 `局部距离 / 参考距离 − 1`，绝对值最大不超过 5%，且至少有两条不共端点的基线（两个相机中心间的直线段，完全相同的位置按同一点计）。`baselines` 给出数量、中位偏差和最大绝对值，比值用小数。验证数据不参与重定尺度。
2. 世界系必须同名，约定 +Z 向上。至少 3 帧外部锚点和所有验证帧都要有完整姿态。对锚点的 `R_外部 @ R_局部.T` 取旋转均值，再取旋转后相机中心到外部中心的平均平移。只求一次，不缩放、不用验证帧对齐。锚点和验证帧分别要求最大位置误差 ≤10 cm、最大完整旋转夹角 ≤1°。只看位置会漏掉绕直线航迹的旋转。若有惯性上方向，变换后与外部 +Z 夹角还须 ≤3°。
3. 通过后，`world_from_local @ c2w` 才是该外部坐标下的相机位姿。世界系可以是场地坐标系。验收范围限于所测轨迹、参考系和这些工程阈值；全场几何精度和其他设备需另测。
