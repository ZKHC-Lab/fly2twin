"""Causal direction hints for the diagnostics timer, never the capture callback.

Counts optical axes near the current camera, not visible surfaces or pixels.
Only already selected RGB frames contribute; the ring is local to one session.
"""

from __future__ import annotations

import math

import numpy as np

from .capture_handoff import consecutive
from .odom_local import _extract_transform


class CaptureAdvice:
    def __init__(self):
        self._times = np.empty(1024)
        self._positions = np.empty((1024, 3))
        self._axes = np.empty((1024, 3))
        self._scene = None
        self._attempt = None
        self._index = -1
        self._reference = None
        self._last_notice = -math.inf
        self._reset("等待采集")

    def _reset(self, reason):
        self._count = 0
        self._streak = 0
        self._clear = 0
        self._turned = 0
        self._notice = None
        self.message = "未知：" + reason
        return self.message

    def poll(self, server):
        """Consume the bounded tail once, even if diagnostics outpace capture."""
        session = server.get("session") or {}
        if not session:
            return "未知：等待采集"
        scene = session["scene_id"]
        # A retried window can reuse the scene name but restarts its frame index.
        attempt = server.get("accepted_count")
        if scene != self._scene or attempt != self._attempt:
            if not consecutive(self._scene, scene):
                self._last_notice = -math.inf
                self._reset("等待新会话位姿")
            self._attempt = attempt
            self._scene, self._index = scene, -1
        samples = session["advice_frames"]
        if session["paused"] or session["source_stale"]:
            if samples:
                self._index = samples[-1][0].index
            return self._reset("采集暂停或图像断流")
        if not samples:
            return "未知：等待本窗口选帧"
        sec, nsec = server["latest_image_stamp"]
        latest = samples[-1][0].stamp
        lag = (sec - latest.sec) + (nsec - latest.nsec) * 1e-9
        if not 0 <= lag <= 2.5 or not 0 <= server["latest_image_wall_age_sec"] <= 2.5:
            self._index = samples[-1][0].index
            return self._reset("选帧滞后或图像过期")
        for frame, odometry, mount in samples:
            if frame.index <= self._index:
                continue
            self._index = frame.index
            if not frame.pose_valid or odometry is None:
                self._reset("缺少图像对应的定位")
                continue
            if not mount or mount["parent_frame_id"] != odometry.child_frame_id:
                self._reset("缺少机体到相机的静态外参")
                continue
            pose = odometry.payload["pose"]
            rotation, center = _extract_transform({
                "rotation": pose["orientation"], "translation": pose["position"],
            })
            body_R_camera, offset = _extract_transform(mount)
            reference = (odometry.frame_id, mount["rotation"], mount["translation"])
            if reference != self._reference:
                self._reset("定位坐标系或外参变化")
                self._reference = reference
            self.observe(frame.stamp.sec + frame.stamp.nsec * 1e-9,
                         center + rotation @ offset, rotation @ body_R_camera,
                         f"{scene.rsplit('-', 1)[-1]} / 帧 {frame.index}")
        return self.message

    def observe(self, t, position, rotation, location):
        """One camera-to-world sample, optical +Z forward, +X right."""
        if not (math.isfinite(t) and np.isfinite(position).all() and np.isfinite(rotation).all()):
            return self._reset("位姿无效")
        if self._count:
            previous = (self._count - 1) % len(self._times)
            dt = t - self._times[previous]
            if dt <= 0:
                self._last_notice = -math.inf
                return self._reset("时间回退或重复")
            if dt > 2.5 or math.dist(position, self._positions[previous]) > max(1., 6 * dt):
                return self._reset("时间或定位不连续")
            if dt < 0.2 - 1e-6:
                return self.message

        axis = rotation[:, 2]
        i = self._count % len(self._times)
        self._times[i], self._positions[i], self._axes[i] = t, position, axis
        self._count += 1
        delta = self._positions[:self._count] - position
        distance_sq = np.einsum("ij,ij->i", delta, delta)
        age = t - self._times[:self._count]
        nearby = (distance_sq <= 4.) & (age <= 180. + 1e-6)
        recent = nearby & (age <= 3. + 1e-6)
        moving = recent.sum() >= 3 and np.any(recent & (distance_sq >= 0.8 ** 2))
        axes = self._axes[:self._count][nearby]
        cos30 = math.cos(math.radians(30))
        reverse = int(np.count_nonzero(axes @ -axis >= cos30))
        risk = moving and reverse < 3
        self._streak = self._streak + 1 if risk else 0
        if self._notice:
            anchor, heading = self._notice
            turn = math.dist(anchor, position) >= 4 and heading @ axis <= 0.5
            self._clear = 0 if risk else self._clear + 1
            self._turned = self._turned + 1 if turn else 0
            if self._clear < 3 and self._turned < 3:
                return self.message  # Keep the original location, not a new alert on each tick.
            self._notice = None
        if self._streak < 3 or t - self._last_notice < 12 - 1e-6:
            self.message = "观察中：暂无补拍提示" if moving else "未知：附近移动样本不足"
            return self.message

        sides = []
        for sign, name in ((-1, "左"), (1, "右")):
            ray = 0.5 * axis + sign * cos30 * rotation[:, 0]
            if np.count_nonzero(axes @ ray >= cos30) < 3:
                sides.append(name)
        xyz = ", ".join(f"{v:.1f}" for v in position)
        text = (f"补拍：{location}，从定位坐标 ({xyz}) m 起，该处反向仅 {reverse} 个样本。"
                "确认安全后，返程朝反向拍，横向错开机位。")
        if sides:
            text += f"兼顾原画面{'、'.join(sides)}侧约 60°。"
        self._last_notice = t
        self._clear = self._turned = 0
        self._notice = (position.copy(), axis.copy())
        self.message = text
        return text
