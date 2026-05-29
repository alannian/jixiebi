from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from config import Config
from real import runtime
from real.udp_protocol import FeedbackPacket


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


def test_udp_runtime_sends_pinocchio_mit_fields_after_targets_ready(monkeypatch):
    monkeypatch.setattr(runtime.Config, "ENABLE_RERUN", False)
    shared = runtime.RealSharedState()
    shared.set_targets(
        np.zeros((Config.NUM_ARMS, 3), dtype=np.float64),
        np.tile([1.0, 0.0, 0.0, 0.0], (Config.NUM_ARMS, 1)),
    )
    transport = FakeTransport([_feedback()])
    runtime.shutdown_event = False

    runtime.run_real_udp_control_loop(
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


def test_udp_runtime_sends_hold_command_until_mujoco_targets_are_ready(monkeypatch):
    monkeypatch.setattr(runtime.Config, "ENABLE_RERUN", False)
    shared = runtime.RealSharedState()
    transport = FakeTransport([_feedback(active_arm_mask=runtime.ACTIVE_ARM_MASK["left"])])
    runtime.shutdown_event = False

    runtime.run_real_udp_control_loop(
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
