from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from config import Config
import runtime
from tcp_protocol import FeedbackPacket


class FakeTransport:
    def __init__(self, feedback):
        self.feedback = list(feedback)
        self.commands = []

    def receive_feedback(self):
        if not self.feedback:
            runtime.shutdown_event = True
            return None
        return self.feedback.pop(0)

    def send_command(self, command):
        self.commands.append(command)
        return 1


class TimeoutTransport:
    def __init__(self):
        self.commands = []

    def receive_feedback(self):
        return None

    def send_command(self, command):
        self.commands.append(command)
        return 1


class FailingSendTransport(FakeTransport):
    def send_command(self, command):
        raise OSError("connection reset")


class StopAfterOneBridge:
    def compute(self, active_arm_mask, elapsed_s, q, qd, body_q, target_pos, target_quat):
        runtime.shutdown_event = True
        values = np.arange(Config.NUM_JOINTS, dtype=np.float64)
        return SimpleNamespace(
            status=0,
            position_rad=values + 0.1,
            velocity_rad_s=values + 0.2,
            kp=np.full(Config.NUM_JOINTS, 3.0),
            kd=np.full(Config.NUM_JOINTS, 0.3),
            feedforward_torque_nm=values + 0.4,
            ee_pos=np.zeros((Config.NUM_ARMS, 3), dtype=np.float64),
            ee_quat=np.tile([1.0, 0.0, 0.0, 0.0], (Config.NUM_ARMS, 1)),
            traj_t=elapsed_s,
        )


class FakeBridge:
    def close(self):
        pass


class FakeMujocoEnv:
    model = object()
    data = object()

    def reset(self, qpos):
        pass

    def forward(self):
        pass

    def get_all_ee_pos(self):
        return np.zeros((Config.NUM_ARMS, 3), dtype=np.float64)

    def get_all_ee_quat(self):
        return np.tile([1.0, 0.0, 0.0, 0.0], (Config.NUM_ARMS, 1))


def _feedback(sequence=1, active_arm_mask=0b11, status_code=0):
    values = np.arange(Config.NUM_JOINTS, dtype=np.float64) * 0.01
    return FeedbackPacket(
        sequence=sequence,
        active_arm_mask=active_arm_mask,
        timestamp_s=1.0,
        status_code=status_code,
        motor_status=np.zeros(Config.NUM_JOINTS, dtype=np.int32),
        position_rad=values,
        velocity_rad_s=values + 0.01,
        torque_nm=values + 0.02,
    )


def test_tcp_runtime_sends_pinocchio_mit_fields_after_targets_ready(monkeypatch):
    monkeypatch.setattr(runtime.Config, "ENABLE_RERUN", False)
    shared = runtime.RealSharedState()
    shared.set_targets(
        np.zeros((Config.NUM_ARMS, 3), dtype=np.float64),
        np.tile([1.0, 0.0, 0.0, 0.0], (Config.NUM_ARMS, 1)),
    )
    transport = FakeTransport([_feedback()])
    runtime.shutdown_event = False

    runtime.run_real_tcp_control_loop(
        mode="both",
        bridge=StopAfterOneBridge(),
        transport=transport,
        shared_state=shared,
    )

    command = transport.commands[0]
    assert command.active_arm_mask == runtime.ACTIVE_ARM_MASK["both"]
    np.testing.assert_allclose(command.position_rad, np.arange(Config.NUM_JOINTS) + 0.1)
    np.testing.assert_allclose(command.velocity_rad_s, np.arange(Config.NUM_JOINTS) + 0.2)
    np.testing.assert_allclose(command.kp, 3.0)
    np.testing.assert_allclose(command.kd, 0.3)
    np.testing.assert_allclose(command.feedforward_torque_nm, np.arange(Config.NUM_JOINTS) + 0.4)


def test_tcp_runtime_sends_hold_command_until_mujoco_targets_are_ready(monkeypatch):
    monkeypatch.setattr(runtime.Config, "ENABLE_RERUN", False)
    shared = runtime.RealSharedState()
    transport = FakeTransport([_feedback(active_arm_mask=runtime.ACTIVE_ARM_MASK["left"])])
    runtime.shutdown_event = False

    runtime.run_real_tcp_control_loop(
        mode="left",
        bridge=StopAfterOneBridge(),
        transport=transport,
        shared_state=shared,
    )

    command = transport.commands[0]
    np.testing.assert_allclose(command.kp, 0.0)
    np.testing.assert_allclose(command.kd, 0.0)
    np.testing.assert_allclose(command.feedforward_torque_nm, 0.0)
    np.testing.assert_allclose(command.position_rad[: Config.ARM_JOINTS], _feedback().position_rad[: Config.ARM_JOINTS])


def test_tcp_runtime_stops_cleanly_when_command_send_fails(monkeypatch):
    monkeypatch.setattr(runtime.Config, "ENABLE_RERUN", False)
    shared = runtime.RealSharedState()
    transport = FailingSendTransport([_feedback(active_arm_mask=runtime.ACTIVE_ARM_MASK["right"])])
    runtime.shutdown_event = False

    runtime.run_real_tcp_control_loop(
        mode="right",
        bridge=StopAfterOneBridge(),
        transport=transport,
        shared_state=shared,
    )


def test_run_real_control_does_not_open_viewer_before_first_feedback(monkeypatch):
    launched_viewers = []
    transport = TimeoutTransport()

    monkeypatch.setattr(runtime, "verify_pinocchio_runtime_available", lambda: None)
    monkeypatch.setattr(runtime, "MujocoSimEnv", FakeMujocoEnv)
    monkeypatch.setattr(runtime, "VIEWER_AVAILABLE", True)
    monkeypatch.setattr(runtime.Config, "ENABLE_VIEWER", True)
    monkeypatch.setattr(runtime.Config, "ENABLE_RERUN", False)
    monkeypatch.setattr(runtime, "REAL_FEEDBACK_TIMEOUT_S", 0.001)
    monkeypatch.setattr(runtime, "REAL_CONTROL_HZ", 1000.0)
    monkeypatch.setattr(runtime, "REAL_VIEWER_FPS", 1000.0)

    def fake_launch_viewer(model, data):
        launched_viewers.append((model, data))
        raise AssertionError("viewer should wait for the first feedback packet")

    monkeypatch.setattr(runtime, "launch_passive_viewer", fake_launch_viewer)
    runtime.shutdown_event = False

    runtime.run_real_control("right", bridge=FakeBridge(), transport=transport)

    assert launched_viewers == []
    assert transport.commands
