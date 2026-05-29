"""Real hardware TCP runtime for Pinocchio MIT joint commands."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

from config import Config, _env_bool, _env_float, _env_int
from mujoco_viewer import VIEWER_AVAILABLE, launch_passive_viewer
from pinocchio_controller import PinocchioRealControllerBridge
from tcp_protocol import FeedbackPacket, MitCommandPacket, ProtocolError
from tcp_transport import RealTcpConfig, RealTcpTransport
from env import MujocoSimEnv
import rerun_viz


LOWER_HOST = os.getenv("AM_D02_LOWER_HOST", "192.168.1.10")
LOWER_PORT = _env_int("AM_D02_LOWER_PORT", 5005)
TCP_TIMEOUT_S = max(0.001, _env_float("AM_D02_TCP_TIMEOUT_S", 0.10))
TCP_CONNECT_TIMEOUT_S = max(0.001, _env_float("AM_D02_TCP_CONNECT_TIMEOUT_S", 1.00))
REAL_CONTROL_HZ = max(1.0, _env_float("AM_D02_REAL_CONTROL_HZ", 500.0))
REAL_FEEDBACK_TIMEOUT_S = max(0.001, _env_float("AM_D02_REAL_FEEDBACK_TIMEOUT_S", 0.20))
REAL_VIEWER_FPS = max(1.0, _env_float("AM_D02_REAL_VIEWER_FPS", 30.0))
REAL_FEEDBACK_ONLY = _env_bool("AM_D02_REAL_FEEDBACK_ONLY", False)

ACTIVE_ARM_MASK = {
    "left": 1 << Config.LEFT_ARM,
    "right": 1 << Config.RIGHT_ARM,
    "both": (1 << Config.LEFT_ARM) | (1 << Config.RIGHT_ARM),
}

shutdown_event = False


class PinocchioUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class RealControlSnapshot:
    q: np.ndarray
    qd: np.ndarray
    tau_actual: np.ndarray
    target_pos: np.ndarray
    target_quat: np.ndarray
    active_arm_mask: int
    targets_ready: bool
    feedback_valid: bool


class RealSharedState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.q = np.zeros(Config.NUM_JOINTS, dtype=np.float64)
        self.qd = np.zeros(Config.NUM_JOINTS, dtype=np.float64)
        self.tau_actual = np.zeros(Config.NUM_JOINTS, dtype=np.float64)
        self.command_position = np.zeros(Config.NUM_JOINTS, dtype=np.float64)
        self.command_velocity = np.zeros(Config.NUM_JOINTS, dtype=np.float64)
        self.command_torque = np.zeros(Config.NUM_JOINTS, dtype=np.float64)
        self.ee_pos = np.zeros((Config.NUM_ARMS, 3), dtype=np.float64)
        self.ee_quat = np.tile([1.0, 0.0, 0.0, 0.0], (Config.NUM_ARMS, 1))
        self.target_pos = np.zeros((Config.NUM_ARMS, 3), dtype=np.float64)
        self.target_quat = np.tile([1.0, 0.0, 0.0, 0.0], (Config.NUM_ARMS, 1))
        self.active_arm_mask = 0
        self.feedback_valid = False
        self.targets_initialized = False

    def update_feedback(self, packet: FeedbackPacket) -> None:
        with self._lock:
            self.q[:] = np.asarray(packet.position_rad, dtype=np.float64).reshape(Config.NUM_JOINTS)
            self.qd[:] = np.asarray(packet.velocity_rad_s, dtype=np.float64).reshape(Config.NUM_JOINTS)
            self.tau_actual[:] = np.asarray(packet.torque_nm, dtype=np.float64).reshape(Config.NUM_JOINTS)
            self.active_arm_mask = int(packet.active_arm_mask)
            self.feedback_valid = True

    def update_control_output(
        self,
        position_rad: np.ndarray,
        velocity_rad_s: np.ndarray,
        torque_nm: np.ndarray,
        ee_pos: np.ndarray,
        ee_quat: np.ndarray,
    ) -> None:
        with self._lock:
            self.command_position[:] = np.asarray(position_rad, dtype=np.float64).reshape(Config.NUM_JOINTS)
            self.command_velocity[:] = np.asarray(velocity_rad_s, dtype=np.float64).reshape(Config.NUM_JOINTS)
            self.command_torque[:] = np.asarray(torque_nm, dtype=np.float64).reshape(Config.NUM_JOINTS)
            self.ee_pos[:] = np.asarray(ee_pos, dtype=np.float64).reshape(Config.NUM_ARMS, 3)
            self.ee_quat[:] = np.asarray(ee_quat, dtype=np.float64).reshape(Config.NUM_ARMS, 4)

    def set_targets(self, target_pos: np.ndarray, target_quat: np.ndarray) -> None:
        with self._lock:
            self.target_pos[:] = np.asarray(target_pos, dtype=np.float64).reshape(Config.NUM_ARMS, 3)
            self.target_quat[:] = np.asarray(target_quat, dtype=np.float64).reshape(Config.NUM_ARMS, 4)
            self.targets_initialized = True

    def snapshot(self) -> RealControlSnapshot:
        with self._lock:
            return RealControlSnapshot(
                q=self.q.copy(),
                qd=self.qd.copy(),
                tau_actual=self.tau_actual.copy(),
                target_pos=self.target_pos.copy(),
                target_quat=self.target_quat.copy(),
                active_arm_mask=int(self.active_arm_mask),
                targets_ready=bool(self.targets_initialized),
                feedback_valid=bool(self.feedback_valid),
            )


def verify_pinocchio_runtime_available() -> None:
    probe = "import pinocchio as pin; print(getattr(pin, '__version__', 'unknown'))"
    try:
        completed = subprocess.run(
            [sys.executable, "-c", probe],
            text=True,
            capture_output=True,
            timeout=10.0,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PinocchioUnavailableError("[Pinocchio Error] importing pinocchio timed out before TCP startup.") from exc

    if completed.returncode == 0:
        version = completed.stdout.strip() or "unknown"
        print(f"[Pinocchio Config] import check passed, version: {version}")
        return

    detail = (completed.stderr or completed.stdout or "").strip()
    if len(detail) > 1200:
        detail = detail[-1200:]
    raise PinocchioUnavailableError(
        "[Pinocchio Error] selected backend cannot import pinocchio safely.\n"
        "Fix the active Python environment so Pinocchio and NumPy use compatible ABI builds.\n"
        f"Probe exit code: {completed.returncode}\n"
        f"{detail}"
    )


def active_arms_for_mode(mode: str) -> tuple[int, ...]:
    if mode == "left":
        return (Config.LEFT_ARM,)
    if mode == "right":
        return (Config.RIGHT_ARM,)
    if mode == "both":
        return (Config.LEFT_ARM, Config.RIGHT_ARM)
    raise ValueError(f"unsupported real arm mode: {mode}")


def _copy_active_arm_values(dst: np.ndarray, src: np.ndarray, active_arm_mask: int) -> np.ndarray:
    result = np.asarray(dst, dtype=np.float64).copy()
    source = np.asarray(src, dtype=np.float64).reshape(Config.NUM_JOINTS)
    for arm in range(Config.NUM_ARMS):
        if (int(active_arm_mask) & (1 << arm)) == 0:
            continue
        arm_slice = slice(arm * Config.ARM_JOINTS, (arm + 1) * Config.ARM_JOINTS)
        result[arm_slice] = source[arm_slice]
    return result


def _copy_active_arm_pose_values(dst: np.ndarray, src: np.ndarray, active_arm_mask: int) -> np.ndarray:
    result = np.asarray(dst, dtype=np.float64).copy()
    source = np.asarray(src, dtype=np.float64).reshape(result.shape)
    for arm in range(Config.NUM_ARMS):
        if (int(active_arm_mask) & (1 << arm)) != 0:
            result[arm] = source[arm]
    return result


def mirror_real_state_to_env(
    env,
    shared_state: RealSharedState,
    active_arm_mask: int,
    initial_target_pos_base: np.ndarray | None = None,
    initial_target_quat_base: np.ndarray | None = None,
) -> None:
    snapshot = shared_state.snapshot()
    if not snapshot.feedback_valid:
        return
    env.set_qpos(_copy_active_arm_values(env.get_qpos(), snapshot.q, active_arm_mask))
    env.set_qvel(_copy_active_arm_values(env.get_qvel(), snapshot.qd, active_arm_mask))
    env.forward()
    if not snapshot.targets_ready:
        target_pos = env.get_all_ee_pos()
        target_quat = env.get_all_ee_quat()
        if initial_target_pos_base is not None:
            target_pos = _copy_active_arm_pose_values(target_pos, initial_target_pos_base, active_arm_mask)
        if initial_target_quat_base is not None:
            target_quat = _copy_active_arm_pose_values(target_quat, initial_target_quat_base, active_arm_mask)
        env.set_all_target_poses_base(target_pos, target_quat)
        for arm, arm_name in enumerate(Config.ARM_NAMES):
            if (active_arm_mask & (1 << arm)) == 0:
                continue
            current_tcp = env.get_all_ee_pos()[arm]
            target_tcp = target_pos[arm]
            distance = float(np.linalg.norm(target_tcp - current_tcp))
            print(
                f"[Real Target] {arm_name}: current_tcp={np.array2string(current_tcp, precision=4)} "
                f"target_tcp={np.array2string(target_tcp, precision=4)} "
                f"distance={distance:.4f}m target_pos=INIT_QPOS_TCP target_quat=INIT_QPOS_TCP"
            )
    target_pos, target_quat = env.get_all_target_poses()
    shared_state.set_targets(target_pos, target_quat)


def _format_joint_values(values: np.ndarray, active_arm_mask: int) -> str:
    result = []
    data = np.asarray(values, dtype=np.float64).reshape(Config.NUM_JOINTS)
    for arm in range(Config.NUM_ARMS):
        if (int(active_arm_mask) & (1 << arm)) == 0:
            continue
        arm_slice = slice(arm * Config.ARM_JOINTS, (arm + 1) * Config.ARM_JOINTS)
        result.extend(float(v) for v in data[arm_slice])
    return ", ".join(f"{value:.3f}" for value in result)


def _zero_command(sequence: int, active_arm_mask: int, q: np.ndarray | None = None) -> MitCommandPacket:
    position = np.zeros(Config.NUM_JOINTS, dtype=np.float64) if q is None else np.asarray(q, dtype=np.float64).reshape(Config.NUM_JOINTS)
    return MitCommandPacket(
        sequence=int(sequence),
        active_arm_mask=int(active_arm_mask),
        position_rad=position.copy(),
        velocity_rad_s=np.zeros(Config.NUM_JOINTS, dtype=np.float64),
        kp=np.zeros(Config.NUM_JOINTS, dtype=np.float64),
        kd=np.zeros(Config.NUM_JOINTS, dtype=np.float64),
        feedforward_torque_nm=np.zeros(Config.NUM_JOINTS, dtype=np.float64),
    )


def _send_command_or_stop(transport, command: MitCommandPacket, label: str) -> bool:
    try:
        transport.send_command(command)
        return True
    except OSError as exc:
        print(f"[TCP Error] failed to send {label}: {exc}")
        return False


def run_real_tcp_control_loop(
    *,
    mode: str,
    bridge,
    transport: RealTcpTransport,
    shared_state: RealSharedState,
    stop_requested=lambda: shutdown_event,
    feedback_only: bool = False,
) -> None:
    active_mask = ACTIVE_ARM_MASK[mode]
    sequence = 0
    last_feedback_time = time.perf_counter()
    last_control_time = last_feedback_time
    period_s = 1.0 / REAL_CONTROL_HZ
    next_tick = time.perf_counter()
    body_q = np.zeros(Config.NUM_BODY_JOINTS, dtype=np.float64)
    zero_pos = np.zeros((Config.NUM_ARMS, 3), dtype=np.float64)
    identity_quat = np.tile([1.0, 0.0, 0.0, 0.0], (Config.NUM_ARMS, 1))

    try:
        while not stop_requested():
            now = time.perf_counter()
            sleep_s = next_tick - now
            if sleep_s > 0.0:
                time.sleep(min(sleep_s, period_s))
                continue
            next_tick = max(next_tick + period_s, time.perf_counter())

            try:
                feedback = transport.receive_feedback()
            except ProtocolError as exc:
                print(f"[TCP Error] invalid feedback packet: {exc}")
                break
            if feedback is None:
                if time.perf_counter() - last_feedback_time > REAL_FEEDBACK_TIMEOUT_S:
                    print(
                        f"[TCP Error] feedback timeout after {REAL_FEEDBACK_TIMEOUT_S:.3f}s "
                        f"from {LOWER_HOST}:{LOWER_PORT}; sending zero MIT command and exiting."
                    )
                    _send_command_or_stop(transport, _zero_command(sequence, active_mask), "zero MIT command")
                    break
                continue
            if feedback.status_code < 0:
                print(f"[TCP Safety] lower controller status={feedback.status_code}; sending zero MIT command and exiting.")
                _send_command_or_stop(transport, _zero_command(sequence, active_mask, feedback.position_rad), "zero MIT command")
                break

            last_feedback_time = time.perf_counter()
            shared_state.update_feedback(feedback)
            snapshot = shared_state.snapshot()
            elapsed_s = max(0.0, last_feedback_time - last_control_time)
            last_control_time = last_feedback_time

            if feedback_only or not snapshot.targets_ready:
                command = _zero_command(sequence, active_mask, snapshot.q)
                shared_state.update_control_output(
                    command.position_rad,
                    command.velocity_rad_s,
                    command.feedforward_torque_nm,
                    zero_pos,
                    identity_quat,
                )
            else:
                result = bridge.compute(
                    active_mask,
                    elapsed_s,
                    snapshot.q,
                    snapshot.qd,
                    body_q,
                    snapshot.target_pos,
                    snapshot.target_quat,
                )
                if result.status < 0:
                    print(f"[TCP Safety] controller status={result.status}; sending zero MIT command and exiting.")
                    _send_command_or_stop(transport, _zero_command(sequence, active_mask, snapshot.q), "zero MIT command")
                    break
                command = MitCommandPacket(
                    sequence=sequence,
                    active_arm_mask=active_mask,
                    position_rad=result.position_rad,
                    velocity_rad_s=result.velocity_rad_s,
                    kp=result.kp,
                    kd=result.kd,
                    feedforward_torque_nm=result.feedforward_torque_nm,
                )
                shared_state.update_control_output(
                    result.position_rad,
                    result.velocity_rad_s,
                    result.feedforward_torque_nm,
                    result.ee_pos,
                    result.ee_quat,
                )
                if Config.ENABLE_RERUN:
                    rerun_viz.log_realtime_step(
                        t=result.traj_t,
                        pos_actual=result.ee_pos,
                        pos_desired=snapshot.target_pos,
                        quat_actual=result.ee_quat,
                        quat_desired=snapshot.target_quat,
                        tau_raw=result.feedforward_torque_nm,
                        tau_total=result.feedforward_torque_nm,
                        cycle_time=elapsed_s * 1000.0,
                        elapsed_s=elapsed_s,
                        q=snapshot.q,
                        qd=snapshot.qd,
                        tau_actual=snapshot.tau_actual,
                        rx_str=_format_joint_values(snapshot.q, active_mask),
                        tx_str=_format_joint_values(result.feedforward_torque_nm, active_mask),
                        tx_label="MIT q/qd/kp/kd/tau_ff via TCP",
                        step_count=sequence,
                    )
            if not _send_command_or_stop(transport, command, "MIT command"):
                break
            sequence = (sequence + 1) & 0xFFFFFFFF
    finally:
        try:
            snapshot = shared_state.snapshot()
            transport.send_command(_zero_command(sequence, active_mask, snapshot.q))
        except Exception:
            pass


def _make_tcp_transport() -> RealTcpTransport:
    return RealTcpTransport(
        RealTcpConfig(
            lower_host=LOWER_HOST,
            lower_port=LOWER_PORT,
            timeout_s=TCP_TIMEOUT_S,
            connect_timeout_s=TCP_CONNECT_TIMEOUT_S,
        )
    )


def run_real_control(arm: str, *, bridge=None, transport: RealTcpTransport | None = None) -> None:
    global shutdown_event
    try:
        verify_pinocchio_runtime_available()
    except PinocchioUnavailableError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from None

    active_mask = ACTIVE_ARM_MASK[arm]
    print("=" * 60)
    print("      AM-DPBSURDF0422 Real TCP Pinocchio MIT Control")
    print("=" * 60)
    print(f"[Real Config] arm={arm} active_mask=0x{active_mask:X}")
    print(f"[Real Config] TCP lower={LOWER_HOST}:{LOWER_PORT}")
    print(f"[Real Config] control_hz={REAL_CONTROL_HZ:.1f} feedback_timeout={REAL_FEEDBACK_TIMEOUT_S:.3f}s")
    print(f"[Real Config] feedback-only diagnostics: {REAL_FEEDBACK_ONLY}")

    shutdown_event = False
    shared_state = RealSharedState()
    env = MujocoSimEnv()
    env.reset(Config.HOME_QPOS)
    env.forward()
    init_env = MujocoSimEnv()
    init_env.reset(Config.INIT_QPOS)
    init_env.forward()
    initial_target_pos_base = init_env.get_all_ee_pos()
    initial_target_quat_base = init_env.get_all_ee_quat()
    viewer = None
    viewer_enabled = VIEWER_AVAILABLE and Config.ENABLE_VIEWER
    owns_transport = transport is None
    if bridge is None:
        bridge = PinocchioRealControllerBridge(active_arm_mask=active_mask)
    if transport is None:
        try:
            transport = _make_tcp_transport()
        except OSError as exc:
            if bridge is not None:
                bridge.close()
            print(f"[TCP Error] failed to connect to {LOWER_HOST}:{LOWER_PORT}: {exc}")
            raise SystemExit(1) from None

    try:
        if Config.ENABLE_RERUN:
            rerun_viz.init_rerun("AM-DPBSURDF0422 Real TCP Pinocchio")
            rerun_viz.setup_realtime_styles()
        control_thread = threading.Thread(
            target=run_real_tcp_control_loop,
            kwargs={
                "mode": arm,
                "bridge": bridge,
                "transport": transport,
                "shared_state": shared_state,
                "feedback_only": REAL_FEEDBACK_ONLY,
            },
            name="real-tcp-control",
            daemon=True,
        )
        control_thread.start()
        try:
            while control_thread.is_alive():
                if viewer is not None and not viewer.is_running():
                    shutdown_event = True
                    break
                mirror_real_state_to_env(
                    env,
                    shared_state,
                    active_mask,
                    initial_target_pos_base,
                    initial_target_quat_base,
                )
                if viewer is None and viewer_enabled and shared_state.snapshot().feedback_valid:
                    viewer = launch_passive_viewer(env.model, env.data)
                    viewer.sync()
                if viewer is not None:
                    viewer.sync()
                time.sleep(1.0 / REAL_VIEWER_FPS)
        except KeyboardInterrupt:
            shutdown_event = True
        control_thread.join(timeout=2.0)
    finally:
        shutdown_event = True
        if viewer is not None:
            viewer.close()
        if bridge is not None:
            bridge.close()
        if owns_transport and transport is not None:
            transport.close()
