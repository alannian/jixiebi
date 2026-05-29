"""TCP transport for real Pinocchio MIT command frames."""

from __future__ import annotations

import socket
from dataclasses import dataclass

from tcp_protocol import (
    FEEDBACK_PACKET_SIZE,
    FeedbackPacket,
    MitCommandPacket,
    ProtocolError,
    pack_command_packet,
    unpack_feedback_packet,
)


@dataclass(frozen=True)
class RealTcpConfig:
    lower_host: str = "192.168.1.10"
    lower_port: int = 5005
    timeout_s: float = 0.10
    connect_timeout_s: float = 1.0
    tcp_nodelay: bool = True


class RealTcpTransport:
    def __init__(self, config: RealTcpConfig, *, socket_obj=None) -> None:
        self.config = config
        self._closed = False
        if socket_obj is None:
            self._socket = socket.create_connection(
                (str(config.lower_host), int(config.lower_port)),
                timeout=float(config.connect_timeout_s),
            )
        else:
            self._socket = socket_obj
        if config.tcp_nodelay:
            self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(float(config.timeout_s))

    def send_command(self, packet: MitCommandPacket) -> int:
        data = pack_command_packet(packet)
        self._socket.sendall(data)
        return len(data)

    def receive_feedback(self) -> FeedbackPacket | None:
        try:
            data = self._recv_exact(FEEDBACK_PACKET_SIZE)
        except TimeoutError:
            return None
        try:
            return unpack_feedback_packet(data)
        except ProtocolError:
            raise

    def _recv_exact(self, size: int) -> bytes:
        chunks = []
        remaining = int(size)
        while remaining > 0:
            try:
                chunk = self._socket.recv(remaining)
            except socket.timeout as exc:
                raise TimeoutError("timed out while receiving TCP frame") from exc
            if not chunk:
                raise ProtocolError("TCP connection closed while receiving feedback frame")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._socket.close()


__all__ = ["RealTcpConfig", "RealTcpTransport"]
