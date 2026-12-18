import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi import HTTPException
from fastapi.testclient import TestClient

from joint_matcher.app import Settings, create_app
from joint_matcher.contract import BatchRequest
from test_app import FakeEngine, payload


class BlockingEngine(FakeEngine):
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.active = self.maximum = self.calls = 0

    def predict(self, groups, deadline):
        self.calls += 1
        self.active += 1
        self.maximum = max(self.maximum, self.active)
        self.started.set()
        self.release.wait(5)
        self.active -= 1
        return super().predict(groups, deadline)


def test_four_http_requests_complete_with_one_model_owner():
    engine = BlockingEngine()
    app = create_app(settings=Settings(queue_size=8), engine_factory=lambda: engine)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=4) as workers:
        jobs = [workers.submit(client.post, "/v1/joint-match", json=payload()) for _ in range(4)]
        assert engine.started.wait(2)
        until = time.monotonic() + 2
        while app.state.queue.qsize() < 3 and time.monotonic() < until:
            time.sleep(0.01)
        try:
            assert app.state.queue.qsize() == 3
        finally:
            engine.release.set()
        assert [job.result(3).status_code for job in jobs] == [200] * 4
        assert engine.maximum == 1
        assert engine.calls == 4


def test_expired_waiter_releases_queue_slot_before_active_inference_finishes():
    engine = BlockingEngine()
    app = create_app(settings=Settings(queue_size=1), engine_factory=lambda: engine)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as workers:
        active = workers.submit(client.post, "/v1/joint-match", json=payload())
        assert engine.started.wait(2)
        try:
            assert client.post("/v1/joint-match", json=payload(),
                               headers={"x-request-timeout-ms": "30"}).status_code == 504
            assert app.state.queue.qsize() == 0
            assert engine.calls == 1
        finally:
            engine.release.set()
        assert active.result(3).status_code == 200


def test_disconnect_removes_waiter_without_releasing_active_model():
    async def scenario():
        engine = BlockingEngine()
        app = create_app(settings=Settings(queue_size=1), engine_factory=lambda: engine)
        endpoint = next(route.endpoint for route in app.routes if route.path == "/v1/joint-match")

        class Request:
            headers = {}

            def __init__(self):
                self.gone = False

            async def is_disconnected(self):
                return self.gone

        async with app.router.lifespan_context(app):
            first_request, second_request = Request(), Request()
            first = asyncio.create_task(endpoint(BatchRequest.model_validate(payload()), first_request))
            assert await asyncio.to_thread(engine.started.wait, 2)
            second = asyncio.create_task(endpoint(BatchRequest.model_validate(payload()), second_request))
            try:
                await asyncio.sleep(0.01)
                assert app.state.queue.qsize() == 1
                second_request.gone = True
                try:
                    await asyncio.wait_for(second, 1)
                    raise AssertionError("Expected disconnect")
                except HTTPException as error:
                    assert error.status_code == 499
                assert app.state.queue.qsize() == 0
                assert engine.calls == engine.maximum == 1
            finally:
                engine.release.set()
            assert (await first)["results"][0]["raw_decision"] == "SELECT"

    asyncio.run(scenario())
