from __future__ import annotations

import socket
import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from config import Config
from tcp_protocol import (
    COMMAND_PACKET_SIZE,
    FEEDBACK_PACKET_SIZE,
    PROTOCOL_VERSION,
    FeedbackPacket,
    MitCommandPacket,
    ProtocolError,
    pack_command_packet,
    pack_feedback_packet,
    unpack_command_packet,
    unpack_feedback_packet,
)
from tcp_transport import RealTcpConfig, RealTcpTransport


def _command() -> MitCommandPacket:
    values = np.arange(Config.NUM_JOINTS, dtype=np.float64)
    return MitCommandPacket(
        sequence=42,
        active_arm_mask=0b11,
        position_rad=values * 0.1,
        velocity_rad_s=values * 0.01,
        kp=np.full(Config.NUM_JOINTS, 2.0),
        kd=np.full(Config.NUM_JOINTS, 0.2),
        feedforward_torque_nm=values * -0.05,
    )


def test_command_packet_round_trips_fixed_little_endian_payload():
    packet = _command()

    encoded = pack_command_packet(packet)
    decoded = unpack_command_packet(encoded)

    assert len(encoded) == COMMAND_PACKET_SIZE
    assert encoded[:4] == b"RMIT"
    assert encoded[4] == PROTOCOL_VERSION
    assert decoded.sequence == packet.sequence
    assert decoded.active_arm_mask == packet.active_arm_mask
    np.testing.assert_allclose(decoded.position_rad, packet.position_rad)
    np.testing.assert_allclose(decoded.velocity_rad_s, packet.velocity_rad_s)
    np.testing.assert_allclose(decoded.kp, packet.kp)
    np.testing.assert_allclose(decoded.kd, packet.kd)
    np.testing.assert_allclose(decoded.feedforward_torque_nm, packet.feedforward_torque_nm)


def test_feedback_packet_round_trips_status_and_joint_feedback():
    values = np.arange(Config.NUM_JOINTS, dtype=np.float64)
    feedback = FeedbackPacket(
        sequence=7,
        active_arm_mask=0b01,
        timestamp_s=123.456,
        status_code=-3,
        motor_status=np.arange(Config.NUM_JOINTS, dtype=np.int32),
        position_rad=values,
        velocity_rad_s=values + 1.0,
        torque_nm=values + 2.0,
    )

    encoded = pack_feedback_packet(feedback)
    decoded = unpack_feedback_packet(encoded)

    assert len(encoded) == FEEDBACK_PACKET_SIZE
    assert decoded.sequence == 7
    assert decoded.active_arm_mask == 0b01
    assert decoded.status_code == -3
    assert decoded.timestamp_s == pytest.approx(123.456)
    np.testing.assert_array_equal(decoded.motor_status, feedback.motor_status)
    np.testing.assert_allclose(decoded.position_rad, feedback.position_rad)
    np.testing.assert_allclose(decoded.velocity_rad_s, feedback.velocity_rad_s)
    np.testing.assert_allclose(decoded.torque_nm, feedback.torque_nm)


def test_protocol_rejects_wrong_length_and_bad_crc():
    encoded = bytearray(pack_command_packet(_command()))

    with pytest.raises(ProtocolError, match="length"):
        unpack_command_packet(bytes(encoded[:-1]))

    encoded[-1] ^= 0xFF
    with pytest.raises(ProtocolError, match="CRC"):
        unpack_command_packet(bytes(encoded))


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)


def test_tcp_transport_sends_command_and_receives_streamed_feedback_on_localhost():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    conn = None
    transport = None
    try:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(1.0)
        transport = RealTcpTransport(
            RealTcpConfig(
                lower_host="127.0.0.1",
                lower_port=server.getsockname()[1],
                timeout_s=0.1,
                connect_timeout_s=0.5,
            ),
        )
        conn, _addr = server.accept()

        sent = transport.send_command(_command())
        data = _recv_exact(conn, COMMAND_PACKET_SIZE)
        assert sent == COMMAND_PACKET_SIZE
        assert unpack_command_packet(data).sequence == 42

        feedback = FeedbackPacket(
            sequence=42,
            active_arm_mask=0b11,
            timestamp_s=1.25,
            status_code=0,
            motor_status=np.zeros(Config.NUM_JOINTS, dtype=np.int32),
            position_rad=np.zeros(Config.NUM_JOINTS),
            velocity_rad_s=np.zeros(Config.NUM_JOINTS),
            torque_nm=np.zeros(Config.NUM_JOINTS),
        )
        encoded_feedback = pack_feedback_packet(feedback)
        split = FEEDBACK_PACKET_SIZE // 2
        conn.sendall(encoded_feedback[:split])
        conn.sendall(encoded_feedback[split:])
        decoded = transport.receive_feedback()
        assert decoded.sequence == 42
    finally:
        if transport is not None:
            transport.close()
        if conn is not None:
            conn.close()
        server.close()
