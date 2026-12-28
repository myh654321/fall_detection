from __future__ import annotations

import unittest

import numpy as np

from fall_detector import (
    FallConfig,
    FallDetector,
    FallState,
    L_ANKLE,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    NOSE,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
)


def make_pose(
    nose: tuple[float, float],
    shoulders: tuple[float, float],
    hips: tuple[float, float],
    knees: tuple[float, float],
    ankles: tuple[float, float],
    bbox: tuple[float, float, float, float],
    track_id: int = 1,
) -> dict:
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.zeros((17,), dtype=np.float32)

    kps[NOSE] = nose
    kps[L_SHOULDER] = (shoulders[0] - 12, shoulders[1])
    kps[R_SHOULDER] = (shoulders[0] + 12, shoulders[1])
    kps[L_HIP] = (hips[0] - 10, hips[1])
    kps[R_HIP] = (hips[0] + 10, hips[1])
    kps[L_KNEE] = (knees[0] - 10, knees[1])
    kps[R_KNEE] = (knees[0] + 10, knees[1])
    kps[L_ANKLE] = (ankles[0] - 10, ankles[1])
    kps[R_ANKLE] = (ankles[0] + 10, ankles[1])

    for idx in (NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE):
        confs[idx] = 0.9

    return {
        "track_id": track_id,
        "bbox": list(bbox),
        "keypoints": kps,
        "keypoint_confs": confs,
    }


def standing_det(x: float = 300.0, track_id: int = 1) -> dict:
    return make_pose(
        nose=(x, 118),
        shoulders=(x, 145),
        hips=(x, 210),
        knees=(x, 255),
        ankles=(x, 295),
        bbox=(x - 30, 100, x + 30, 300),
        track_id=track_id,
    )


def sitting_det(x: float = 300.0, track_id: int = 1) -> dict:
    return make_pose(
        nose=(x, 155),
        shoulders=(x, 180),
        hips=(x, 240),
        knees=(x + 30, 245),
        ankles=(x + 30, 295),
        bbox=(x - 35, 140, x + 45, 298),
        track_id=track_id,
    )


def bending_tie_shoes_det(x: float = 300.0, track_id: int = 1) -> dict:
    return make_pose(
        nose=(x + 60, 215),
        shoulders=(x + 50, 200),
        hips=(x, 225),
        knees=(x, 265),
        ankles=(x, 298),
        bbox=(x - 25, 185, x + 75, 300),
        track_id=track_id,
    )


def squatting_det(x: float = 300.0, track_id: int = 1) -> dict:
    return make_pose(
        nose=(x + 22, 195),
        shoulders=(x + 20, 210),
        hips=(x, 255),
        knees=(x + 25, 260),
        ankles=(x, 298),
        bbox=(x - 30, 180, x + 40, 300),
        track_id=track_id,
    )


def fallen_horizontal_det(x: float = 300.0, y_floor: float = 290.0, track_id: int = 1) -> dict:
    return make_pose(
        nose=(x + 75, y_floor - 16),
        shoulders=(x + 55, y_floor - 14),
        hips=(x - 15, y_floor - 8),
        knees=(x - 55, y_floor - 6),
        ankles=(x - 90, y_floor - 4),
        bbox=(x - 95, y_floor - 32, x + 85, y_floor + 8),
        track_id=track_id,
    )


class FallDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = FallConfig(confirm_seconds=2.0)
        self.detector = FallDetector(self.cfg)

    def _run_sequence(
        self,
        steps: list[tuple[float, dict]],
        roi: np.ndarray | None = None,
    ) -> tuple[list[FallState], list]:
        states: list[FallState] = []
        events: list = []
        for ts, det in steps:
            statuses, evs = self.detector.update(ts, [det], roi_polygon=roi)
            tid = det["track_id"]
            if tid in statuses:
                states.append(statuses[tid].state)
            events.extend(evs)
        return states, events

    def test_1_standing_walking_no_false_positive(self) -> None:
        steps = [(i * 0.1, standing_det(300 + i * 2.0)) for i in range(51)]
        states, events = self._run_sequence(steps)
        self.assertTrue(all(s == FallState.NORMAL for s in states))
        self.assertEqual(len(events), 0)

    def test_2_sitting_slowly_no_false_positive(self) -> None:
        steps = [(i * 0.1, standing_det()) for i in range(15)]
        steps += [(1.5 + i * 0.1, sitting_det()) for i in range(50)]
        states, events = self._run_sequence(steps)
        self.assertTrue(all(s == FallState.NORMAL for s in states))
        self.assertEqual(len(events), 0)

    def test_3_bending_tie_shoes_no_false_positive(self) -> None:
        steps = [(i * 0.1, standing_det()) for i in range(15)]
        steps += [(1.5 + i * 0.1, bending_tie_shoes_det()) for i in range(15)]
        steps += [(3.0 + i * 0.1, standing_det()) for i in range(15)]
        states, events = self._run_sequence(steps)
        self.assertNotIn(FallState.FALLEN, states)
        self.assertEqual(len(events), 0)

    def test_4_squatting_slowly_no_false_positive(self) -> None:
        steps = [(i * 0.1, standing_det()) for i in range(15)]
        steps += [(1.5 + i * 0.1, squatting_det()) for i in range(40)]
        states, events = self._run_sequence(steps)
        self.assertTrue(all(s == FallState.NORMAL for s in states))
        self.assertEqual(len(events), 0)

    def test_5_sudden_fall_confirmed(self) -> None:
        steps = [(i * 0.1, standing_det()) for i in range(15)]
        for k in range(1, 5):
            alpha = k / 4.0
            ts = 1.4 + k * 0.1
            det = make_pose(
                nose=(300 + 75 * alpha, 118 + (274 - 118) * alpha),
                shoulders=(300 + 55 * alpha, 145 + (276 - 145) * alpha),
                hips=(300 - 15 * alpha, 210 + (282 - 210) * alpha),
                knees=(300 - 55 * alpha, 255 + (284 - 255) * alpha),
                ankles=(300 - 90 * alpha, 295 + (286 - 295) * alpha),
                bbox=(300 - 30 - 65 * alpha, 100 + 158 * alpha, 300 + 30 + 55 * alpha, 298),
            )
            steps.append((ts, det))
        steps += [(1.9 + i * 0.1, fallen_horizontal_det()) for i in range(26)]

        states, events = self._run_sequence(steps)
        self.assertIn(FallState.SUSPECTED, states)
        self.assertEqual(states[-1], FallState.FALLEN)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].triggered_by_drop)

    def test_6_quick_recovery_prevents_alert(self) -> None:
        steps = [(i * 0.1, standing_det()) for i in range(15)]
        steps += [(1.5 + i * 0.1, fallen_horizontal_det()) for i in range(8)]
        steps += [(2.3 + i * 0.1, standing_det()) for i in range(20)]

        states, events = self._run_sequence(steps)
        self.assertIn(FallState.SUSPECTED, states)
        self.assertNotIn(FallState.FALLEN, states)
        self.assertEqual(states[-1], FallState.NORMAL)
        self.assertEqual(len(events), 0)

    def test_7_recovery_after_confirmed_fall(self) -> None:
        steps = [(i * 0.1, standing_det()) for i in range(15)]
        steps += [(1.5 + i * 0.1, fallen_horizontal_det()) for i in range(26)]
        steps += [(4.1 + i * 0.1, standing_det()) for i in range(14)]

        states, events = self._run_sequence(steps)
        self.assertEqual(len(events), 1)
        self.assertIn(FallState.FALLEN, states)
        self.assertEqual(states[-1], FallState.NORMAL)

    def test_8_slow_slump_motionless_triggers_fall(self) -> None:
        steps = [(i * 0.1, fallen_horizontal_det()) for i in range(52)]
        states, events = self._run_sequence(steps)
        self.assertEqual(states[-1], FallState.FALLEN)
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0].triggered_by_drop)

    def test_9_roi_filtering_ignores_outside_person(self) -> None:
        roi = np.array([[0, 0], [200, 0], [200, 400], [0, 400]], dtype=np.int32)
        steps = [(i * 0.1, standing_det(x=300)) for i in range(15)]
        steps += [(1.5 + i * 0.1, fallen_horizontal_det(x=300)) for i in range(30)]
        states, events = self._run_sequence(steps, roi=roi)
        self.assertEqual(len(states), 0)
        self.assertEqual(len(events), 0)

    def test_10_track_handoff_preserves_suspected_fall(self) -> None:
        steps = [(i * 0.1, standing_det(x=300, track_id=1)) for i in range(15)]
        steps += [(1.5 + i * 0.1, fallen_horizontal_det(x=300, track_id=1)) for i in range(5)]
        steps += [(2.3 + i * 0.1, fallen_horizontal_det(x=305, track_id=2)) for i in range(20)]
        states, events = self._run_sequence(steps)
        self.assertIn(FallState.SUSPECTED, states)
        self.assertEqual(states[-1], FallState.FALLEN)
        self.assertEqual(len(events), 1)

    def test_11_emit_on_suspected_and_mark_rejected(self) -> None:
        cfg = FallConfig(emit_on_suspected=True, suspect_emit_seconds=0.5, confirm_seconds=2.0)
        det = FallDetector(cfg)
        frm = np.zeros((240, 320, 3), dtype=np.uint8)
        sus_events = []
        for i in range(15):
            _, evs = det.update(i * 0.1, [standing_det(track_id=1)], frame=frm)
            sus_events.extend(evs)
        for i in range(8):
            _, evs = det.update(1.5 + i * 0.1, [fallen_horizontal_det(track_id=1)], frame=frm)
            sus_events.extend(evs)
        self.assertEqual(len(sus_events), 1)
        self.assertEqual(sus_events[0].trigger_state, FallState.SUSPECTED)
        self.assertEqual(len(sus_events[0].key_frames), 6)

        det.mark_rejected(1, 2.2)
        for i in range(10):
            st, evs = det.update(2.3 + i * 0.1, [fallen_horizontal_det(track_id=1)], frame=frm)
            self.assertEqual(st[1].state, FallState.NORMAL)
            self.assertEqual(len(evs), 0)

    def test_12_drop_and_vanish_behind_obstacle_triggers_vanished(self) -> None:
        cfg = FallConfig(vanish_confirm_seconds=2.5, enable_vanish_detection=True)
        det = FallDetector(cfg)
        frm = np.zeros((360, 640, 3), dtype=np.uint8)
        evs_all = []
        for i in range(15):
            _, evs = det.update(i * 0.1, [standing_det(x=300, track_id=1)], frame=frm)
            evs_all.extend(evs)
        for k in range(1, 4):
            alpha = k / 3.0
            drop_det = make_pose(
                nose=(300, 118 + 90 * alpha),
                shoulders=(300, 145 + 85 * alpha),
                hips=(300, 210 + 60 * alpha),
                knees=(300, 255 + 25 * alpha),
                ankles=(300, 295),
                bbox=(270, 100 + 80 * alpha, 330, 300),
                track_id=1,
            )
            _, evs = det.update(1.4 + k * 0.1, [drop_det], frame=frm)
            evs_all.extend(evs)
        for i in range(27):
            _, evs = det.update(1.8 + i * 0.1, [], frame=frm)
            evs_all.extend(evs)
        vanish_evs = [e for e in evs_all if e.trigger_state == FallState.VANISHED]
        self.assertEqual(len(vanish_evs), 1)
        self.assertGreaterEqual(len(vanish_evs[0].key_frames), 4)

    def test_13_normal_walk_off_edge_does_not_trigger_vanished(self) -> None:
        cfg = FallConfig(vanish_confirm_seconds=2.0, enable_vanish_detection=True)
        det = FallDetector(cfg)
        frm = np.zeros((360, 640, 3), dtype=np.uint8)
        evs_all = []
        for i in range(15):
            x = 160 - i * 10
            _, evs = det.update(i * 0.1, [standing_det(x=x, track_id=1)], frame=frm)
            evs_all.extend(evs)
        for i in range(25):
            _, evs = det.update(1.5 + i * 0.1, [], frame=frm)
            evs_all.extend(evs)
        self.assertEqual(len(evs_all), 0)

    def test_14_global_frame_ring_provides_prefall_for_new_id(self) -> None:
        cfg = FallConfig(confirm_seconds=1.0, slow_confirm_seconds=1.5)
        det = FallDetector(cfg)
        frm = np.zeros((360, 640, 3), dtype=np.uint8)
        for i in range(20):
            det.update(i * 0.1, [], frame=frm)
        evs_all = []
        for i in range(25):
            _, evs = det.update(2.0 + i * 0.1, [fallen_horizontal_det(x=300, track_id=99)], frame=frm)
            evs_all.extend(evs)
        self.assertEqual(len(evs_all), 1)
        self.assertEqual(len(evs_all[0].key_frames), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
