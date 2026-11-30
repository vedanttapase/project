import asyncio
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ws_hub import Hub  # noqa: E402


class TestHub(unittest.IsolatedAsyncioTestCase):
    async def test_every_subscriber_receives_every_message(self):
        hub = Hub()
        hub.bind_loop(asyncio.get_running_loop())
        _, a = hub.subscribe()
        _, b = hub.subscribe()
        hub.publish({"type": "incident", "data": {"id": 1}})
        await asyncio.sleep(0)
        self.assertEqual((await a.get())["data"]["id"], 1)
        self.assertEqual((await b.get())["data"]["id"], 1)

    async def test_publish_from_another_thread_is_delivered(self):
        hub = Hub()
        hub.bind_loop(asyncio.get_running_loop())
        _, queue = hub.subscribe()
        worker = threading.Thread(target=lambda: hub.publish({"type": "camera_status", "data": {"state": "streaming"}}))
        worker.start()
        worker.join()
        message = await asyncio.wait_for(queue.get(), 2)
        self.assertEqual(message["data"]["state"], "streaming")

    async def test_unsubscribed_client_gets_nothing(self):
        hub = Hub()
        hub.bind_loop(asyncio.get_running_loop())
        cid, queue = hub.subscribe()
        hub.unsubscribe(cid)
        hub.publish({"type": "x"})
        await asyncio.sleep(0)
        self.assertTrue(queue.empty())
        self.assertEqual(hub.client_count, 0)

    async def test_slow_client_drops_its_own_oldest_and_never_blocks(self):
        hub = Hub(queue_size=3)
        hub.bind_loop(asyncio.get_running_loop())
        _, slow = hub.subscribe()
        _, fast = hub.subscribe()
        for i in range(10):
            hub.publish({"n": i})
            await asyncio.sleep(0)
            fast.get_nowait()  # the fast client keeps up
        self.assertEqual(slow.qsize(), 3)
        remaining = [slow.get_nowait()["n"] for _ in range(3)]
        self.assertEqual(remaining, [7, 8, 9])  # newest kept
        self.assertGreater(hub.dropped, 0)

    def test_publish_without_loop_is_a_safe_no_op(self):
        Hub().publish({"type": "x"})  # must not raise

    def test_publish_after_loop_closed_does_not_raise(self):
        hub = Hub()
        loop = asyncio.new_event_loop()
        hub.bind_loop(loop)
        loop.close()
        hub.publish({"type": "x"})  # shutdown race: must be swallowed, not propagated

if __name__ == "__main__":
    unittest.main()
