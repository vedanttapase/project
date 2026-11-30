"""Fan-out of real backend events to connected dashboard clients.

Camera worker threads call publish() from outside the event loop. publish() is thread-safe:
it hands the message to the loop with call_soon_threadsafe. Each client has a bounded queue.
A slow or stalled browser loses its own oldest messages; it never blocks a camera worker
or other clients.

Supports channel-based pub/sub per docs/websocket-protocol.md:
- 'alerts': global or scoped alert events
- 'detections': raw AI detection updates
- 'cameras:status' or 'camera_status': camera status changes
- 'camera:<camera_id>': scoped stream for specific camera
- 'feed_frame': live frame previews
- 'system': operational announcements
- '*': wildcard subscription (default)
"""

from __future__ import annotations

import asyncio
import itertools
import threading
from typing import Any, Iterable, Optional, Sequence, Set

DEFAULT_QUEUE_SIZE = 200


class Hub:
    def __init__(self, queue_size: int = DEFAULT_QUEUE_SIZE) -> None:
        self._queue_size = queue_size
        self._clients: dict[int, asyncio.Queue] = {}
        self._channels: dict[int, Set[str]] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.dropped = 0

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    def subscribe(self, channels: Optional[Sequence[str]] = None) -> tuple[int, asyncio.Queue]:
        queue: asyncio.Queue = asyncio.Queue(maxsize=self._queue_size)
        subs = set(channels) if channels is not None else {"*"}
        with self._lock:
            client_id = next(self._ids)
            self._clients[client_id] = queue
            self._channels[client_id] = subs
        return client_id, queue

    def unsubscribe(self, client_id: int) -> None:
        with self._lock:
            self._clients.pop(client_id, None)
            self._channels.pop(client_id, None)

    def set_channels(self, client_id: int, channels: Iterable[str]) -> Set[str]:
        with self._lock:
            if client_id in self._channels:
                self._channels[client_id] = set(channels)
                return set(self._channels[client_id])
            return set()

    def add_channels(self, client_id: int, channels: Iterable[str]) -> Set[str]:
        with self._lock:
            if client_id in self._channels:
                # If wildcard was set and specific channels are added, remove wildcard
                if "*" in self._channels[client_id] and set(channels) != {"*"}:
                    self._channels[client_id].remove("*")
                self._channels[client_id].update(channels)
                return set(self._channels[client_id])
            return set()

    def remove_channels(self, client_id: int, channels: Iterable[str]) -> Set[str]:
        with self._lock:
            if client_id in self._channels:
                self._channels[client_id].difference_update(channels)
                return set(self._channels[client_id])
            return set()

    def get_channels(self, client_id: int) -> Set[str]:
        with self._lock:
            return set(self._channels.get(client_id, set()))

    def publish(self, message: dict[str, Any]) -> None:
        """Safe to call from any thread. Drops silently if no event loop is bound yet."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._fan_out, message)
        except RuntimeError:  # loop closed during shutdown
            return

    def _matches(self, client_subs: Set[str], message: dict[str, Any]) -> bool:
        if "*" in client_subs:
            return True

        msg_type = message.get("type")
        msg_channel = message.get("channel")
        cam_id = message.get("camera_id")

        payload = message.get("payload")
        if isinstance(payload, dict) and not cam_id:
            cam_id = payload.get("camera_id")

        data = message.get("data")
        if isinstance(data, dict) and not cam_id:
            cam_id = data.get("camera_id") or data.get("camera")

        targets: Set[str] = set()
        if msg_channel:
            targets.add(msg_channel)
        if msg_type:
            targets.add(msg_type)
            if msg_type in ("alert", "incident"):
                targets.add("alerts")
            elif msg_type in ("detection", "detections"):
                targets.add("detections")
            elif msg_type in ("camera_status", "cameras:status"):
                targets.add("cameras:status")
                targets.add("camera_status")
            elif msg_type in ("feed_frame", "frame"):
                targets.add("feed_frame")
            elif msg_type == "system":
                targets.add("system")

        if cam_id:
            targets.add(f"camera:{cam_id}")

        return bool(client_subs.intersection(targets))

    def _fan_out(self, message: dict[str, Any]) -> None:
        with self._lock:
            client_items = list(self._clients.items())
            subs_map = dict(self._channels)

        for client_id, queue in client_items:
            client_subs = subs_map.get(client_id, {"*"})
            if not self._matches(client_subs, message):
                continue

            if queue.full():
                try:
                    queue.get_nowait()  # drop this client's oldest message
                    self.dropped += 1
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(message)
            except asyncio.QueueFull:
                self.dropped += 1
