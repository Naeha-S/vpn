"""Runtime node for tinyvpn."""

from __future__ import annotations

import argparse
import logging
import socket
import threading
import time
from dataclasses import dataclass

from .config import NodeConfig, PeerConfig, load_config
from .congestion import AdaptivePacer
from .control_plane import KeepaliveManager, ReconnectStrategy, RttTracker
from .crypto import (
    HANDSHAKE_INIT,
    HANDSHAKE_REPLY,
    ReplayWindow,
    SecureChannel,
    SessionMaterial,
    build_handshake_init,
    complete_handshake,
    fingerprint,
    load_private_key,
    load_public_key,
    public_key_bytes,
    respond_handshake_init,
)
from .dashboard import DashboardServer
from .data_plane import BufferedWriter, DataPlaneMetrics, TunBatchReader
from .dpi import decode_packet
from .fragmentation import Fragmenter, Reassembler
from .logger import PacketFlowLogger, setup_logging
from .metrics import MetricsRegistry
from .plugins import LoggingPlugin, PacketContext, PacketFilterPlugin, PluginManager, TrafficShapingPlugin
from .protocol import (
    CONTROL_KEEPALIVE,
    CONTROL_KEEPALIVE_ACK,
    HEADER_LEN,
    MSG_CONTROL,
    MSG_DATA,
    PacketHeader,
    VERSION,
    build_header,
    decode_control,
    decode_route_layer,
    encode_keepalive,
    encode_keepalive_ack,
    encode_route_layer,
)
from .routing import RouteManager
from .tun import TunDevice, create_tun


@dataclass(slots=True)
class PendingHandshake:
    peer_name: str
    address: tuple[str, int]
    state: object
    created_at: float


class PeerState:
    def __init__(self, config: PeerConfig | None, material: SessionMaterial, address: tuple[str, int], mtu: int):
        self.config = config
        self.peer_id = fingerprint(material.peer_static)
        self.material = material
        self.address = address
        self.virtual_ip = material.peer_virtual_ip
        self.keepalive_seconds = material.keepalive_seconds
        self.send_channel = SecureChannel(material.send_key)
        self.recv_channel = SecureChannel(material.recv_key)
        self.replay = ReplayWindow()
        self.fragmenter = Fragmenter(max(256, mtu - 160))
        self.reassembler = Reassembler()
        self.pacer = AdaptivePacer()
        self.last_seen = time.time()
        self.last_send = 0.0
        self.lock = threading.Lock()
        # Production-grade additions
        self.rtt_tracker = RttTracker(window_size=32)
        self.keepalive_manager = KeepaliveManager(
            interval_seconds=material.keepalive_seconds,
            timeout_seconds=material.keepalive_seconds * 4
        )

    def needs_rekey(self, max_seconds: int, max_bytes: int) -> bool:
        return (
            self.send_channel.age_seconds >= max_seconds
            or self.send_channel.bytes_encrypted >= max_bytes
        )


class VpnNode:
    def __init__(self, config: NodeConfig, debug: bool = False):
        self.config = config
        self.debug = debug
        # Structured logging with professional output
        self.log = setup_logging("naeha", debug=debug)
        self.log.info("Initializing NaehaVPN node (role=%s)", config.role)
        
        self.private_key = load_private_key(config.private_key_file)
        self.metrics = MetricsRegistry()
        self.metrics.set_connection_mode(self._describe_connection_mode())
        self.data_plane_metrics = DataPlaneMetrics()
        self.plugins = self._build_plugins()
        self.route_manager = RouteManager(config.tun)
        self.pending: dict[int, PendingHandshake] = {}
        self.peers_by_id: dict[str, PeerState] = {}
        self.peers_by_tunnel: dict[int, PeerState] = {}
        self.peers_by_ip: dict[str, PeerState] = {}
        self.peer_configs = {peer.name: peer for peer in config.peers}
        self.allowed_peer_ids = self._load_allowed_peer_ids()
        self.running = threading.Event()
        self.tun: TunDevice | None = None
        self.sock: socket.socket | None = None
        self.buffered_writer: BufferedWriter | None = None
        self.tun_reader: TunBatchReader | None = None
        self.dashboard: DashboardServer | None = None
        self._connect_lock = threading.Lock()
        # Resilience and observability
        self.reconnect_strategy = ReconnectStrategy()
        self.packet_flow_log = PacketFlowLogger(enabled=debug)

    def _describe_connection_mode(self) -> str:
        if self.config.role == "client":
            if len(self.config.route_chain) > 1:
                return f"client-multihop-{len(self.config.route_chain)}"
            return "client-single-hop"
        if len(self.config.peers) > 1:
            return "server-multi-peer"
        return "server-single-peer"

    def _build_plugins(self) -> PluginManager:
        plugins = []
        for name in self.config.enable_plugins:
            if name == "logging":
                plugins.append(LoggingPlugin(self.log))
            elif name == "packet-filter":
                plugins.append(PacketFilterPlugin())
            elif name == "traffic-shaper":
                plugins.append(TrafficShapingPlugin(delay_ms=2.0))
        return PluginManager(plugins)

    def _load_allowed_peer_ids(self) -> dict[str, PeerConfig]:
        out: dict[str, PeerConfig] = {}
        for peer in self.config.peers:
            peer_id = fingerprint(public_key_bytes(load_public_key(peer.public_key_file)))
            out[peer_id] = peer
        return out

    def start(self) -> None:
        self.running.set()
        try:
            self.tun = create_tun(
                self.config.tun.name,
                self.config.tun.address,
                self.config.tun.netmask,
                self.config.tun.mtu,
            )
            self.tun_reader = TunBatchReader(self.tun, batch_size=16, read_timeout=0.01)
            self.route_manager.apply()
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind((self.config.listen_host, self.config.listen_port))
            self.sock.settimeout(1.0)
            self.buffered_writer = BufferedWriter(self.sock, batch_size=8, flush_interval=0.001)
            
            self.log.info("NaehaVPN %s started: %s:%d role=%s", 
                         "V3.0", self.config.listen_host, self.config.listen_port, self.config.role)
        except Exception as e:
            self.log.error("Failed to start VPN node: %s", e, exc_info=True)
            raise

        if self.config.dashboard.enabled:
            self.dashboard = DashboardServer(
                self.metrics,
                self.config.dashboard.host,
                self.config.dashboard.port,
                self.config.dashboard.interval_seconds,
            )
            self.dashboard.start()

        threading.Thread(target=self._recv_loop, daemon=True, name="udp-recv").start()
        threading.Thread(target=self._keepalive_loop, daemon=True, name="keepalive").start()
        threading.Thread(target=self._stats_loop, daemon=True, name="stats").start()

        if self.config.role == "client":
            try:
                self._connect_all()
                self.reconnect_strategy.reset()
            except Exception as e:
                self.log.warning("Initial connection attempt failed: %s", e)
            threading.Thread(target=self._reconnect_loop, daemon=True, name="reconnect").start()

        self._tun_loop()

    def stop(self) -> None:
        self.running.clear()
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
        if self.tun:
            try:
                self.tun.close()
            except OSError:
                pass
        try:
            self.route_manager.cleanup()
        except Exception as exc:
            self.log.debug("route cleanup failed: %s", exc)

    def _connect_all(self) -> None:
        for peer in self.config.peers:
            if peer.host and peer.port:
                self._initiate_handshake(peer)

    def _initiate_handshake(self, peer_cfg: PeerConfig) -> None:
        remote_static = load_public_key(peer_cfg.public_key_file)
        state, wire = build_handshake_init(
            self.private_key,
            remote_static,
            self.config.tun.address,
            network_name=self.config.network_name,
            keepalive_seconds=peer_cfg.persistent_keepalive,
        )
        self.pending[state.session_id] = PendingHandshake(
            peer_name=peer_cfg.name,
            address=(peer_cfg.host or "127.0.0.1", int(peer_cfg.port or self.config.listen_port)),
            state=state,
            created_at=time.time(),
        )
        assert self.sock is not None
        self.sock.sendto(wire, (peer_cfg.host, peer_cfg.port))
        self.metrics.inc("handshake_count")

    def _install_peer(self, peer_cfg: PeerConfig | None, material: SessionMaterial, address: tuple[str, int]) -> PeerState:
        existing = self.peers_by_id.get(fingerprint(material.peer_static))
        if existing is not None:
            self.peers_by_tunnel.pop(existing.material.tunnel_id, None)
            if existing.virtual_ip:
                self.peers_by_ip.pop(existing.virtual_ip, None)
        peer = PeerState(peer_cfg, material, address, self.config.tun.mtu)
        self.peers_by_id[peer.peer_id] = peer
        self.peers_by_tunnel[material.tunnel_id] = peer
        if peer.virtual_ip and peer.virtual_ip != "0.0.0.0":
            self.peers_by_ip[peer.virtual_ip] = peer
        if peer_cfg and peer_cfg.advertised_tun_ip:
            self.peers_by_ip[peer_cfg.advertised_tun_ip] = peer
        self.metrics.register_peer(peer.peer_id, self._describe_connection_mode())
        self.metrics.peer_handshake(peer.peer_id)
        self.plugins.emit("peer_up", peer_id=peer.peer_id, address=address)
        return peer

    def _recv_loop(self) -> None:
        assert self.sock is not None
        while self.running.is_set():
            try:
                packet, address = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError as e:
                self.log.debug("Socket receive error: %s", e)
                self.data_plane_metrics.record_socket_error(is_send=False)
                continue

            if not packet:
                continue
                
            # MANDATORY DEBUG LOG
            self.log.info("RECV: raw packet size = %d", len(packet))
            self.data_plane_metrics.record_socket_recv()
            
            self.data_plane_metrics.record_socket_error(is_send=False) if packet else None
            
            if packet[0] == HANDSHAKE_INIT:
                self._handle_handshake_init(packet, address)
                continue
            if packet[0] == HANDSHAKE_REPLY:
                self._handle_handshake_reply(packet, address)
                continue
            if len(packet) < HEADER_LEN:
                self.metrics.inc("packet_drops")
                self.data_plane_metrics.record_tun_in(0, len(packet))
                continue

            header = PacketHeader.unpack(packet)
            if header.version != VERSION:
                self.metrics.inc("packet_drops")
                continue
            peer = self.peers_by_tunnel.get(header.tunnel_id)
            if peer is None:
                self.metrics.inc("auth_failures")
                continue
            self._handle_encrypted(peer, header, packet[HEADER_LEN:], address)

    def _handle_handshake_init(self, packet: bytes, address: tuple[str, int]) -> None:
        result = respond_handshake_init(
            self.private_key,
            packet,
            network_name=self.config.network_name,
        )
        if result is None:
            self.metrics.inc("auth_failures")
            return
        material, reply = result
        peer_id = fingerprint(material.peer_static)
        peer_cfg = self.allowed_peer_ids.get(peer_id)
        if self.config.role == "server" and self.allowed_peer_ids and peer_cfg is None:
            self.metrics.inc("auth_failures")
            return
        peer = self._install_peer(peer_cfg, material, address)
        assert self.sock is not None
        self.sock.sendto(reply, address)
        self.metrics.inc("handshake_count")
        self.log.info("peer connected peer=%s addr=%s", peer.peer_id, address)
        self._send_control(peer, encode_keepalive(time.monotonic_ns()))

    def _handle_handshake_reply(self, packet: bytes, address: tuple[str, int]) -> None:
        session_id = int.from_bytes(packet[1:5], "big")
        pending = self.pending.pop(session_id, None)
        if pending is None:
            return
        material = complete_handshake(
            pending.state,
            packet,
            network_name=self.config.network_name,
        )
        if material is None:
            self.metrics.inc("auth_failures")
            return
        
        rtt_ms = (time.time() - pending.created_at) * 1000
        peer_cfg = self.peer_configs[pending.peer_name]
        if peer_cfg.advertised_tun_ip:
            material.peer_virtual_ip = peer_cfg.advertised_tun_ip
        peer = self._install_peer(peer_cfg, material, address)
        
        # Record RTT in tracker for continuous monitoring
        peer.rtt_tracker.record(rtt_ms)
        peer.keepalive_manager.record_receive()
        
        self.metrics.peer_rtt(peer.peer_id, rtt_ms, peer.pacer.rate_bps)
        self.log.info("handshake complete peer=%s addr=%s rtt_ms=%.1f", peer.peer_id, address, rtt_ms)
        self._send_control(peer, encode_keepalive(time.monotonic_ns()))

    def _handle_encrypted(self, peer: PeerState, header: PacketHeader, ciphertext: bytes, address: tuple[str, int]) -> None:
        aad = header.pack()
        plaintext = peer.recv_channel.decrypt(header.sequence, ciphertext, aad, peer.replay)
        if plaintext is None:
            self.log.error("DECRYPT FAIL: error (seq=%d)", header.sequence)
            self.data_plane_metrics.record_decrypt_failed()
            self.metrics.inc("auth_failures")
            self.metrics.peer_loss(peer.peer_id)
            self.metrics.peer_error(peer.peer_id, f"decrypt-failed msg_type={header.msg_type} tunnel_id={header.tunnel_id}")
            peer.pacer.record_loss()
            self.data_plane_metrics.record_socket_error(is_send=False)
            return

        self.log.info("DECRYPT OK: size = %d", len(plaintext))
        self.data_plane_metrics.record_decrypt_success()

        # Track decrypted packet
        self.data_plane_metrics.record_decrypt(1, len(plaintext))
        
        if peer.address != address:
            peer.address = address
        peer.last_seen = time.time()
        self.metrics.peer_rx(peer.peer_id, len(plaintext))

        context = PacketContext(peer_id=peer.peer_id, direction="inbound", control=header.msg_type == MSG_CONTROL)
        plaintext = self.plugins.apply_receive(plaintext, context)
        if plaintext is None:
            return

        payload = peer.reassembler.add(
            header.tunnel_id,
            header.fragment_id,
            header.fragment_index,
            header.fragment_count,
            plaintext,
        )
        if payload is None:
            self.metrics.inc("fragment_rx_pending")
            return
        self.metrics.inc("fragment_reassembled")

        if header.msg_type == MSG_CONTROL:
            self._handle_control(peer, payload)
            return

        try:
            next_peer_id, inner = decode_route_layer(payload)
        except Exception:
            next_peer_id, inner = None, payload
        if next_peer_id:
            self._forward_to_peer(next_peer_id, inner)
            return
        if self.config.debug.dpi:
            self.log.debug("dpi %s", decode_packet(inner))
        assert self.tun is not None
        
        self.log.info("WRITE TUN: size = %d", len(inner))
        self.data_plane_metrics.record_tun_write()
        self.tun.write(inner)
        self.data_plane_metrics.record_tun_out(1, len(inner))

    def _handle_control(self, peer: PeerState, payload: bytes) -> None:
        ctrl_type, value = decode_control(payload)
        if ctrl_type == CONTROL_KEEPALIVE:
            peer.keepalive_manager.record_receive()
            self._send_control(peer, encode_keepalive_ack(value))
        elif ctrl_type == CONTROL_KEEPALIVE_ACK:
            rtt_ms = (time.monotonic_ns() - value) / 1_000_000
            peer.rtt_tracker.record(rtt_ms)
            peer.keepalive_manager.record_receive()
            peer.pacer.record_rtt(rtt_ms)
            self.metrics.peer_rtt(peer.peer_id, rtt_ms, peer.pacer.rate_bps)

    def _forward_to_peer(self, peer_id: str, inner_wire: bytes) -> None:
        peer = self.peers_by_id.get(peer_id)
        if peer is None or self.sock is None:
            self.metrics.inc("packet_drops")
            return
        peer.pacer.wait_for_send(len(inner_wire))
        self.sock.sendto(inner_wire, peer.address)
        self.metrics.peer_tx(peer.peer_id, len(inner_wire))

    def _build_wires(self, peer: PeerState, payload: bytes, msg_type: int) -> list[bytes]:
        wires = []
        for fragment in peer.fragmenter.fragment(payload):
            sequence = peer.send_channel.next_sequence()
            header = build_header(
                msg_type=msg_type,
                tunnel_id=peer.material.tunnel_id,
                sequence=sequence,
                fragment_id=fragment.fragment_id,
                fragment_index=fragment.index,
                fragment_count=fragment.count,
            )
            aad = header.pack()
            ciphertext = peer.send_channel.encrypt(sequence, fragment.payload, aad)
            wires.append(aad + ciphertext)
        return wires

    def _send_payload(self, peer: PeerState, payload: bytes, msg_type: int) -> None:
        # Use buffered writer for reduced syscalls and better throughput
        assert self.buffered_writer is not None
        for wire in self._build_wires(peer, payload, msg_type):
            peer.pacer.wait_for_send(len(wire))
            self.buffered_writer.write(wire, peer.address)
            peer.last_send = time.time()
            self.metrics.peer_tx(peer.peer_id, len(wire))
            self.data_plane_metrics.record_encrypt(1, len(wire))

    def _send_control(self, peer: PeerState, payload: bytes) -> None:
        self._send_payload(peer, payload, MSG_CONTROL)

    def _select_outbound_peer(self, packet: bytes) -> PeerState | None:
        if self.config.role == "client":
            first_hop = self.config.route_chain[0] if self.config.route_chain else (self.config.peers[0].name if self.config.peers else None)
            if not first_hop:
                return None
            return self.peers_by_id.get(self._peer_id_for_name(first_hop))
        if len(packet) >= 20:
            dst_ip = ".".join(str(part) for part in packet[16:20])
            return self.peers_by_ip.get(dst_ip)
        return None

    def _peer_id_for_name(self, name: str) -> str:
        peer_cfg = self.peer_configs[name]
        return fingerprint(public_key_bytes(load_public_key(peer_cfg.public_key_file)))

    def _build_multihop_payload(self, packet: bytes) -> bytes:
        if len(self.config.route_chain) < 2:
            return packet
        inner = packet
        next_peer_id: str | None = None
        for hop_name in reversed(self.config.route_chain[1:]):
            peer = self.peers_by_id.get(self._peer_id_for_name(hop_name))
            if peer is None:
                raise RuntimeError(f"Route hop {hop_name} is not connected")
            route_layer = encode_route_layer(next_peer_id, inner)
            wires = self._build_wires(peer, route_layer, MSG_DATA)
            if len(wires) != 1:
                raise RuntimeError("Multi-hop encapsulation exceeded one packet; lower the tunnel MTU")
            inner = wires[0]
            next_peer_id = peer.peer_id
        return encode_route_layer(next_peer_id, inner)

    def _tun_loop(self) -> None:
        assert self.tun_reader is not None
        while self.running.is_set():
            # Read multiple packets in a batch for better throughput
            batch = self.tun_reader.read_batch()
            if not batch.packets:
                time.sleep(0.001)  # Avoid busy-wait
                continue
            
            if not self.peers_by_id:
                self.data_plane_metrics.record_batch(len(batch))
                continue
            
            self.data_plane_metrics.record_tun_in(len(batch), sum(len(p) for p in batch.packets))
            self.data_plane_metrics.record_batch(len(batch))
            
            # Process each packet in the batch
            for packet in batch.packets:
                if len(packet) < 20 or (packet[0] >> 4) != 4:
                    continue
                
                peer = self._select_outbound_peer(packet)
                if peer is None:
                    self.metrics.inc("packet_drops")
                    self.data_plane_metrics.record_tun_out(1, len(packet))
                    continue
                
                try:
                    payload = self._build_multihop_payload(packet) if self.config.role == "client" else encode_route_layer(None, packet)
                    if self.config.role == "client" and len(self.config.route_chain) < 2:
                        payload = encode_route_layer(None, packet)
                    
                    ctx = PacketContext(peer_id=peer.peer_id, direction="outbound", control=False)
                    payload = self.plugins.apply_send(payload, ctx)
                    if payload is None:
                        continue
                    
                    self._send_payload(peer, payload, MSG_DATA)
                except Exception as e:
                    self.log.debug("Error processing TUN packet: %s", e)
                    self.metrics.inc("packet_drops")

    def _keepalive_loop(self) -> None:
        while self.running.is_set():
            time.sleep(1.0)
            for peer in list(self.peers_by_id.values()):
                # Use keepalive manager for stale detection
                if peer.keepalive_manager.is_stale():
                    self.metrics.peer_inactive(peer.peer_id)
                    self.log.warning("Peer stale: %s (no keepalives for %.1fs)", 
                                   peer.peer_id, peer.keepalive_manager.time_since_last_receive())
                
                # Send keepalive if needed
                if peer.keepalive_manager.should_send():
                    peer.keepalive_manager.record_send()
                    self._send_control(peer, encode_keepalive(time.monotonic_ns()))
                
                # Check for rekey
                if peer.needs_rekey(self.config.session_max_seconds, self.config.session_max_bytes):
                    self.metrics.inc("rekey_count")
                    self.metrics.peer_rekey(peer.peer_id)
                    if peer.config and peer.config.host and peer.config.port:
                        self._initiate_handshake(peer.config)
            
            # Flush any pending writes in buffer
            if self.buffered_writer:
                self.buffered_writer.flush()

    def _reconnect_loop(self) -> None:
        while self.running.is_set():
            time.sleep(0.5)
            
            # Check if we have active peers
            active = any(
                time.time() - peer.last_seen < (peer.keepalive_seconds * 3)
                for peer in self.peers_by_id.values()
            )
            
            if active:
                # Reset backoff on successful connection
                if self.reconnect_strategy.get_attempt_count() > 0:
                    self.reconnect_strategy.reset()
                continue
            
            # Attempt reconnection with exponential backoff
            delay = self.reconnect_strategy.next_delay()
            with self._connect_lock:
                try:
                    self._connect_all()
                    self.reconnect_strategy.reset()
                except Exception as e:
                    self.log.debug("Reconnect attempt failed: %s", e)
            
            time.sleep(delay)

    def _stats_loop(self) -> None:
        while self.running.is_set():
            time.sleep(5.0)
            snap = self.metrics.snapshot()
            self.log.info(
                "peers=%s handshakes=%s rekeys=%s auth_failures=%s drops=%s",
                snap["active_peers"],
                snap["counters"].get("handshake_count", 0),
                snap["counters"].get("rekey_count", 0),
                snap["counters"].get("auth_failures", 0),
                snap["counters"].get("packet_drops", 0),
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NaehaVPN node runner - Production-grade VPN client/server")
    parser.add_argument("--config", required=True, help="Path to a NaehaVPN JSON config file")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging and packet flow tracking")
    parser.add_argument("--stats", action="store_true", help="Print detailed statistics to console")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    
    # Use structured logging from logger module
    node = VpnNode(cfg, debug=args.debug)
    try:
        node.start()
    except KeyboardInterrupt:
        node.log.info("Shutdown signal received")
    except Exception as e:
        node.log.error("Fatal error: %s", e, exc_info=True)
    finally:
        node.stop()
        node.log.info("NaehaVPN stopped")
