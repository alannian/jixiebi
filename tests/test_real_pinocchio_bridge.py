from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from config import Config
from real.pinocchio_controller import PinocchioRealControllerBridge


class FakeArmBackend:
    def __init__(self, value: float) -> None:
        self.value = float(value)
        self.calls = []

    def compute(self, q, qd, target_pos, target_quat, body_q=None, elapsed_s: float = 0.0):
        self.calls.append(
            {
                "q": np.asarray(q, dtype=np.float64).copy(),
                "qd": np.asarray(qd, dtype=np.float64).copy(),
                "target_pos": np.asarray(target_pos, dtype=np.float64).copy(),
                "target_quat": np.asarray(target_quat, dtype=np.float64).copy(),
                "body_q": None if body_q is None else np.asarray(body_q, dtype=np.float64).copy(),
                "elapsed_s": float(elapsed_s),
            }
        )
        return {
            "status": 0,
            "q_des": np.full(Config.ARM_JOINTS, self.value, dtype=np.float64),
            "qd_des": np.full(Config.ARM_JOINTS, self.value + 0.1, dtype=np.float64),
            "kp": np.full(Config.ARM_JOINTS, self.value + 0.2, dtype=np.float64),
            "kd": np.full(Config.ARM_JOINTS, self.value + 0.3, dtype=np.float64),
            "tau_ff": np.full(Config.ARM_JOINTS, self.value + 0.4, dtype=np.float64),
            "ee_pos": np.array([self.value, 0.2, 0.3], dtype=np.float64),
            "ee_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }

    def compute_fk(self, q, body_q=None):
        _ = q, body_q
        return (
            np.array([self.value, 0.0, 0.0], dtype=np.float64),
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        )

    def close(self):
        pass


class FakeDynamicsBackend(FakeArmBackend):
    def __init__(self) -> None:
        super().__init__(0.0)

    def compute_gravity_torque(self, q, body_q=None):
        _ = q, body_q
        return np.arange(Config.ARM_JOINTS, dtype=np.float64)

    def compute_feedforward_torque(self, q, qd, body_q=None):
        _ = q, body_q
        return self.compute_gravity_torque(q) + np.asarray(qd, dtype=np.float64).reshape(Config.ARM_JOINTS) * 0.5


def _inputs():
    q = np.arange(Config.NUM_JOINTS, dtype=np.float64) * 0.01
    qd = np.zeros(Config.NUM_JOINTS, dtype=np.float64)
    body_q = np.zeros(Config.NUM_BODY_JOINTS, dtype=np.float64)
    target_pos = np.zeros((Config.NUM_ARMS, 3), dtype=np.float64)
    target_quat = np.tile([1.0, 0.0, 0.0, 0.0], (Config.NUM_ARMS, 1))
    return q, qd, body_q, target_pos, target_quat


def test_pinocchio_bridge_left_mask_zeroes_right_arm_mit_fields():
    left = FakeArmBackend(1.0)
    right = FakeArmBackend(2.0)
    bridge = PinocchioRealControllerBridge(left_backend=left, right_backend=right)
    q, qd, body_q, target_pos, target_quat = _inputs()

    out = bridge.compute(1 << Config.LEFT_ARM, 0.001, q, qd, body_q, target_pos, target_quat)

    assert out.status == 0
    np.testing.assert_allclose(out.position_rad[: Config.ARM_JOINTS], 1.0)
    np.testing.assert_allclose(out.velocity_rad_s[: Config.ARM_JOINTS], 1.1)
    np.testing.assert_allclose(out.kp[: Config.ARM_JOINTS], 1.2)
    np.testing.assert_allclose(out.kd[: Config.ARM_JOINTS], 1.3)
    np.testing.assert_allclose(out.feedforward_torque_nm[: Config.ARM_JOINTS], 1.4)
    np.testing.assert_allclose(out.position_rad[Config.ARM_JOINTS :], q[Config.ARM_JOINTS :])
    np.testing.assert_allclose(out.kp[Config.ARM_JOINTS :], 0.0)
    assert len(left.calls) == 1
    assert right.calls == []


def test_pinocchio_bridge_right_mask_zeroes_left_arm_mit_fields():
    left = FakeArmBackend(1.0)
    right = FakeArmBackend(2.0)
    bridge = PinocchioRealControllerBridge(left_backend=left, right_backend=right)
    q, qd, body_q, target_pos, target_quat = _inputs()

    out = bridge.compute(1 << Config.RIGHT_ARM, 0.001, q, qd, body_q, target_pos, target_quat)

    np.testing.assert_allclose(out.kp[: Config.ARM_JOINTS], 0.0)
    np.testing.assert_allclose(out.position_rad[Config.ARM_JOINTS :], 2.0)
    np.testing.assert_allclose(out.feedforward_torque_nm[Config.ARM_JOINTS :], 2.4)
    assert left.calls == []
    assert len(right.calls) == 1


def test_pinocchio_bridge_nonfinite_input_returns_safety_status_and_zero_gains():
    bridge = PinocchioRealControllerBridge(
        left_backend=FakeArmBackend(1.0),
        right_backend=FakeArmBackend(2.0),
    )
    q, qd, body_q, target_pos, target_quat = _inputs()
    q[Config.ARM_JOINTS] = np.nan

    out = bridge.compute(1 << Config.RIGHT_ARM, 0.001, q, qd, body_q, target_pos, target_quat)

    assert out.status < 0
    np.testing.assert_allclose(out.kp, 0.0)
    np.testing.assert_allclose(out.kd, 0.0)
    np.testing.assert_allclose(out.feedforward_torque_nm, 0.0)


def test_pinocchio_bridge_fk_only_returns_pose_and_hold_command():
    bridge = PinocchioRealControllerBridge(
        left_backend=FakeArmBackend(1.0),
        right_backend=FakeArmBackend(2.0),
    )
    q, _, body_q, _, _ = _inputs()

    out = bridge.compute_fk((1 << Config.LEFT_ARM) | (1 << Config.RIGHT_ARM), q, body_q)

    assert out.status == 0
    np.testing.assert_allclose(out.position_rad, q)
    np.testing.assert_allclose(out.kp, 0.0)
    np.testing.assert_allclose(out.ee_pos[:, 0], [1.0, 2.0])


def test_feedforward_contract_gravity_equals_gc_when_velocity_is_zero():
    backend = FakeDynamicsBackend()
    q = np.arange(Config.ARM_JOINTS, dtype=np.float64) * 0.1
    qd = np.zeros(Config.ARM_JOINTS, dtype=np.float64)

    np.testing.assert_allclose(
        backend.compute_feedforward_torque(q, qd),
        backend.compute_gravity_torque(q),
    )
    np.testing.assert_allclose(
        backend.compute_feedforward_torque(q, np.ones(Config.ARM_JOINTS)),
        backend.compute_gravity_torque(q) + 0.5,
    )


def test_real_runtime_constructs_pinocchio_bridge(monkeypatch):
    from real import runtime

    calls = []

    class FakeBridge:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def close(self):
            pass

    class FakeEnv:
        model = object()
        data = object()

        def reset(self, q):
            _ = q

        def forward(self):
            pass

        def get_all_ee_pos(self):
            return np.zeros((Config.NUM_ARMS, 3))

        def get_all_ee_quat(self):
            return np.tile([1.0, 0.0, 0.0, 0.0], (Config.NUM_ARMS, 1))

    class FakeTransport:
        def close(self):
            pass

    def fake_thread(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(start=lambda: None, is_alive=lambda: False, join=lambda timeout=None: None)

    monkeypatch.setattr(runtime, "verify_pinocchio_runtime_available", lambda: None)
    monkeypatch.setattr(runtime, "PinocchioRealControllerBridge", FakeBridge)
    monkeypatch.setattr(runtime, "MujocoSimEnv", FakeEnv)
    monkeypatch.setattr(runtime, "_make_udp_transport", lambda: FakeTransport())
    monkeypatch.setattr(runtime, "VIEWER_AVAILABLE", False)
    monkeypatch.setattr(runtime.Config, "ENABLE_RERUN", False)
    monkeypatch.setattr(runtime.threading, "Thread", fake_thread)

    runtime.run_real_control("right")

    assert calls
    assert calls[0]["kwargs"]["mode"] == "right"
