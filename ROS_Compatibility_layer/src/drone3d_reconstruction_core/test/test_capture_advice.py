"""CPU-only replay of the direction hints, independent of ROS and saved routes."""

from types import SimpleNamespace as NS
import unittest

import numpy as np

from drone3d_reconstruction_core.capture_advice import CaptureAdvice


def sample(i, z, mount=True):
    q = dict(x=0., y=0., z=0., w=1.)
    body = dict(position=dict(x=0., y=0., z=z), orientation=q)
    tf = dict(parent_frame_id="body", translation=dict(x=0., y=0., z=0.), rotation=q)
    frame = NS(index=i, stamp=NS(sec=10 + int(z), nsec=int(z % 1 * 1e9)), pose_valid=True)
    odom = NS(frame_id="odom", child_frame_id="body", payload=dict(pose=body))
    return frame, odom, tf if mount else None


def status(samples, scene="cs-saaaaaaaaaaaaaaaa-w0"):
    last = samples[-1][0].stamp
    return dict(session=dict(advice_frames=samples, scene_id=scene, paused=False, source_stale=False),
                latest_image_stamp=(last.sec, last.nsec), latest_image_wall_age_sec=0.)


class CaptureAdviceTest(unittest.TestCase):
    def test_ordered_replay_debounce_cooldown_and_clock_origin(self):
        for origin in (0.233333, 1_700_000_000.233333):
            tracker = CaptureAdvice()
            text = [tracker.observe(origin+i/10, np.array([0., 0., i/10]), np.eye(3), str(i))
                    for i in range(150)]
            # 0.8 m motion at t=0.8, then two more 5 Hz checks. No periodic nagging.
            self.assertFalse(any(m.startswith("补拍") for m in text[:12]))
            self.assertIn("补拍：12，", text[12])
            self.assertEqual(set(text[12:]), {text[12]})

    def test_sustained_turn_gets_a_new_anchor_but_a_single_turn_does_not(self):
        tracker = CaptureAdvice()
        right = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        messages = [tracker.observe(i/4, np.array([0., 0., i/4]),
                                    right if i == 55 or i >= 60 else np.eye(3), str(i))
                    for i in range(63)]
        self.assertEqual(set(messages[6:62]), {messages[6]})
        self.assertIn("补拍：62，", messages[-1])
        for i in range(63, 83):
            result = tracker.observe(i/4, np.array([0., 0., 15.5]), right, str(i))
        self.assertTrue(result.startswith("未知"))

    def test_stationary_and_prior_reverse_have_no_alerts(self):
        tracker = CaptureAdvice()
        for i in range(12):
            message = tracker.observe(i/4, np.zeros(3), np.diag([-1., 1., -1.]), "turn")
            self.assertTrue(message.startswith("未知"))
        for i in range(9):
            message = tracker.observe(3+i/4, np.array([0., 0., i/4]), np.eye(3), "return")
            self.assertFalse(message.startswith("补拍"))

    def test_optical_right_is_not_world_right(self):
        tracker = CaptureAdvice()
        tilted = np.diag([-1., -1., 1.])
        right = tilted @ np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        for i in range(3):
            tracker.observe(i/4, np.zeros(3), right, "right")
        for i in range(7):
            text = tracker.observe(1+i/4, np.array([0., 0., i/4]), tilted, "now")
        self.assertIn("左侧", text)
        self.assertNotIn("右", text)

    def test_poll_idempotent_across_windows_not_sessions(self):
        tracker = CaptureAdvice()
        first = status([sample(i, i/4) for i in range(6)])
        for _ in range(10):
            self.assertFalse(tracker.poll(first).startswith("补拍"))
        second = status([sample(0, 1.5)], "cs-saaaaaaaaaaaaaaaa-w1")
        self.assertIn("补拍：w1 / 帧 0", tracker.poll(second))
        self.assertTrue(tracker.poll(status([sample(0, 1.75)], "cs-sbbbbbbbbbbbbbbbb-w0")).startswith("未知"))

    def test_missing_or_stale_input_clears_hold_immediately(self):
        for condition in ("pose", "mount", "frame", "pause", "age", "lag", "jump"):
            with self.subTest(condition=condition):
                tracker = CaptureAdvice()
                self.assertTrue(tracker.poll(status([sample(i, i/4) for i in range(7)])).startswith("补拍"))
                frame, odom, mount = sample(7, 1.75, mount=condition != "mount")
                frame.pose_valid = condition != "pose"
                if condition == "frame":
                    odom.child_frame_id = "wrong-body"
                if condition == "jump":
                    odom.payload["pose"]["position"]["x"] = 100.
                update = status([(frame, odom, mount)])
                update["session"]["paused"] = condition == "pause"
                if condition == "age":
                    update["latest_image_wall_age_sec"] = 3.
                if condition == "lag":
                    update["latest_image_stamp"] = (15, 0)
                self.assertTrue(tracker.poll(update).startswith("未知"))

    def test_retry_does_not_reuse_previous_anchor(self):
        tracker = CaptureAdvice()
        run = status([sample(i, i/4) for i in range(7)])
        self.assertTrue(tracker.poll(dict(run, accepted_count=1)).startswith("补拍"))
        retry = status([sample(0, 2.)])
        self.assertTrue(tracker.poll(dict(retry, accepted_count=2)).startswith("未知"))
