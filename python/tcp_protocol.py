"""Fixed-size TCP protocol frames for real MIT joint commands and feedback."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

from config import Config


MAGIC = b"RMIT"
PROTOCOL_VERSION = 1
COMMAND_TYPE = 1
FEEDBACK_TYPE = 2
HEADER_STRUCT = struct.Struct("<4sBBHII")
CRC_STRUCT = struct.Struct("<I")
COMMAND_DOUBLE_FIELDS = 5
FEEDBACK_DOUBLE_FIELDS = 3
COMMAND_PAYLOAD_DOUBLES = Config.NUM_JOINTS * COMMAND_DOUBLE_FIELDS
FEEDBACK_PAYLOAD_DOUBLES = Config.NUM_JOINTS * FEEDBACK_DOUBLE_FIELDS
COMMAND_PAYLOAD_SIZE = COMMAND_PAYLOAD_DOUBLES * 8
FEEDBACK_STATUS_SIZE = Config.NUM_JOINTS * 4
FEEDBACK_PAYLOAD_SIZE = 8 + 4 + FEEDBACK_STATUS_SIZE + FEEDBACK_PAYLOAD_DOUBLES * 8
COMMAND_PACKET_SIZE = HEADER_STRUCT.size + COMMAND_PAYLOAD_SIZE + CRC_STRUCT.size
FEEDBACK_PACKET_SIZE = HEADER_STRUCT.size + FEEDBACK_PAYLOAD_SIZE + CRC_STRUCT.size


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class MitCommandPacket:
    sequence: int
    active_arm_mask: int
    position_rad: np.ndarray
    velocity_rad_s: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    feedforward_torque_nm: np.ndarray


@dataclass(frozen=True)
class FeedbackPacket:
    sequence: int
    active_arm_mask: int
    timestamp_s: float
    status_code: int
    motor_status: np.ndarray
    position_rad: np.ndarray
    velocity_rad_s: np.ndarray
    torque_nm: np.ndarray


def _as_joint_array(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype="<f8")
    if array.shape != (Config.NUM_JOINTS,):
        raise ValueError(f"{name} must have shape ({Config.NUM_JOINTS},)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _as_motor_status(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype="<i4")
    if array.shape != (Config.NUM_JOINTS,):
        raise ValueError(f"motor_status must have shape ({Config.NUM_JOINTS},)")
    return array


def _pack_header(packet_type: int, sequence: int, active_arm_mask: int, payload_size: int) -> bytes:
    return HEADER_STRUCT.pack(
        MAGIC,
        PROTOCOL_VERSION,
        int(packet_type),
        0,
        int(sequence) & 0xFFFFFFFF,
        (int(active_arm_mask) & 0xFFFF) | ((int(payload_size) & 0xFFFF) << 16),
    )


def _split_mask_and_payload_size(mask_and_size: int) -> tuple[int, int]:
    return int(mask_and_size) & 0xFFFF, (int(mask_and_size) >> 16) & 0xFFFF


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _append_crc(data: bytes) -> bytes:
    return data + CRC_STRUCT.pack(_crc32(data))


def _verify_packet(data: bytes, *, expected_size: int, expected_type: int, expected_payload_size: int) -> tuple[int, int, memoryview]:
    if len(data) != int(expected_size):
        raise ProtocolError(f"invalid packet length: expected {expected_size}, got {len(data)}")
    body = data[:-CRC_STRUCT.size]
    received_crc = CRC_STRUCT.unpack(data[-CRC_STRUCT.size :])[0]
    actual_crc = _crc32(body)
    if received_crc != actual_crc:
        raise ProtocolError(f"CRC mismatch: expected 0x{received_crc:08X}, computed 0x{actual_crc:08X}")
    magic, version, packet_type, _reserved, sequence, mask_and_size = HEADER_STRUCT.unpack(
        body[: HEADER_STRUCT.size]
    )
    if magic != MAGIC:
        raise ProtocolError("invalid magic")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"unsupported protocol version: {version}")
    if packet_type != int(expected_type):
        raise ProtocolError(f"unexpected packet type: {packet_type}")
    active_arm_mask, payload_size = _split_mask_and_payload_size(mask_and_size)
    if payload_size != int(expected_payload_size):
        raise ProtocolError(f"invalid payload size: expected {expected_payload_size}, got {payload_size}")
    return int(sequence), active_arm_mask, memoryview(body)[HEADER_STRUCT.size :]


def pack_command_packet(packet: MitCommandPacket) -> bytes:
    fields = (
        _as_joint_array(packet.position_rad, "position_rad"),
        _as_joint_array(packet.velocity_rad_s, "velocity_rad_s"),
        _as_joint_array(packet.kp, "kp"),
        _as_joint_array(packet.kd, "kd"),
        _as_joint_array(packet.feedforward_torque_nm, "feedforward_torque_nm"),
    )
    payload = np.concatenate(fields).astype("<f8", copy=False).tobytes()
    header = _pack_header(COMMAND_TYPE, packet.sequence, packet.active_arm_mask, len(payload))
    return _append_crc(header + payload)


def unpack_command_packet(data: bytes) -> MitCommandPacket:
    sequence, active_arm_mask, payload = _verify_packet(
        data,
        expected_size=COMMAND_PACKET_SIZE,
        expected_type=COMMAND_TYPE,
        expected_payload_size=COMMAND_PAYLOAD_SIZE,
    )
    values = np.frombuffer(payload, dtype="<f8", count=COMMAND_PAYLOAD_DOUBLES).copy()
    fields = values.reshape(COMMAND_DOUBLE_FIELDS, Config.NUM_JOINTS)
    return MitCommandPacket(
        sequence=sequence,
        active_arm_mask=active_arm_mask,
        position_rad=fields[0],
        velocity_rad_s=fields[1],
        kp=fields[2],
        kd=fields[3],
        feedforward_torque_nm=fields[4],
    )


def pack_feedback_packet(packet: FeedbackPacket) -> bytes:
    motor_status = _as_motor_status(packet.motor_status)
    fields = (
        _as_joint_array(packet.position_rad, "position_rad"),
        _as_joint_array(packet.velocity_rad_s, "velocity_rad_s"),
        _as_joint_array(packet.torque_nm, "torque_nm"),
    )
    payload = b"".join(
        [
            struct.pack("<di", float(packet.timestamp_s), int(packet.status_code)),
            motor_status.astype("<i4", copy=False).tobytes(),
            np.concatenate(fields).astype("<f8", copy=False).tobytes(),
        ]
    )
    header = _pack_header(FEEDBACK_TYPE, packet.sequence, packet.active_arm_mask, len(payload))
    return _append_crc(header + payload)


def unpack_feedback_packet(data: bytes) -> FeedbackPacket:
    sequence, active_arm_mask, payload = _verify_packet(
        data,
        expected_size=FEEDBACK_PACKET_SIZE,
        expected_type=FEEDBACK_TYPE,
        expected_payload_size=FEEDBACK_PAYLOAD_SIZE,
    )
    timestamp_s, status_code = struct.unpack("<di", payload[:12])
    offset = 12
    motor_status = np.frombuffer(payload[offset : offset + FEEDBACK_STATUS_SIZE], dtype="<i4").copy()
    offset += FEEDBACK_STATUS_SIZE
    values = np.frombuffer(payload[offset:], dtype="<f8", count=FEEDBACK_PAYLOAD_DOUBLES).copy()
    fields = values.reshape(FEEDBACK_DOUBLE_FIELDS, Config.NUM_JOINTS)
    return FeedbackPacket(
        sequence=sequence,
        active_arm_mask=active_arm_mask,
        timestamp_s=float(timestamp_s),
        status_code=int(status_code),
        motor_status=motor_status,
        position_rad=fields[0],
        velocity_rad_s=fields[1],
        torque_nm=fields[2],
    )


__all__ = [
    "COMMAND_PACKET_SIZE",
    "FEEDBACK_PACKET_SIZE",
    "PROTOCOL_VERSION",
    "FeedbackPacket",
    "MitCommandPacket",
    "ProtocolError",
    "pack_command_packet",
    "pack_feedback_packet",
    "unpack_command_packet",
    "unpack_feedback_packet",
]
