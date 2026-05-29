"""UDP transport for real Pinocchio MIT command frames."""

from __future__ import annotations

import socket
from dataclasses import dataclass

from real.udp_protocol import (
    FEEDBACK_PACKET_SIZE,
    FeedbackPacket,
    MitCommandPacket,
    ProtocolError,
    pack_command_packet,
    unpack_feedback_packet,
)


@dataclass(frozen=True)
class RealUdpConfig:
    lower_host: str = "192.168.1.10"
    lower_port: int = 5005
    local_host: str = "0.0.0.0"
    local_port: int = 5006
    timeout_s: float = 0.10


class RealUdpTransport:
    def __init__(self, config: RealUdpConfig, *, socket_obj=None) -> None:
        self.config = config
        self._lower_addr = (str(config.lower_host), int(config.lower_port))
        self._socket = socket_obj if socket_obj is not None else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._closed = False
        self._socket.settimeout(float(config.timeout_s))
        if socket_obj is None:
            self._socket.bind((str(config.local_host), int(config.local_port)))

    def send_command(self, packet: MitCommandPacket) -> int:
        data = pack_command_packet(packet)
        return int(self._socket.sendto(data, self._lower_addr))

    def receive_feedback(self) -> FeedbackPacket | None:
        try:
            data, _addr = self._socket.recvfrom(FEEDBACK_PACKET_SIZE + 64)
        except socket.timeout:
            return None
        try:
            return unpack_feedback_packet(data)
        except ProtocolError:
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._socket.close()


__all__ = ["RealUdpConfig", "RealUdpTransport"]
