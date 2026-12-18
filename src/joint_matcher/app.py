import asyncio
import json
import logging
import math
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .contract import SCHEMA, BatchRequest

log = logging.getLogger("joint_matcher")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PendingQueue:
    """Bounded waiting jobs; cancelled callers release their queue slot immediately."""

    def __init__(self, maxsize):
        self.maxsize = maxsize
        self.jobs = deque()
        self.available = asyncio.Event()

    def qsize(self):
        return len(self.jobs)

    def put_nowait(self, job):
        if len(self.jobs) >= self.maxsize:
            raise asyncio.QueueFull()
        self.jobs.append(job)
        self.available.set()

    async def get(self):
        while not self.jobs:
            self.available.clear()
            await self.available.wait()
        return self.jobs.popleft()

    def remove(self, job):
        # Match identity: descriptions and query IDs may repeat across HTTP requests.
        for index, pending in enumerate(self.jobs):
            if pending is job:
                del self.jobs[index]
                break


async def wait_for_disconnect(request):
    while not await request.is_disconnected():
        await asyncio.sleep(0.05)


@dataclass(frozen=True)
class Settings:
    model_directory: Path = PROJECT_ROOT / "models" / "mmbert_joint_full"
    threads: int = 6
    batch_size: int = 2
    queue_size: int = 8
    max_request_seconds: float = 10

    @classmethod
    def environment(cls):
        directory = Path(os.getenv("MODEL_DIRECTORY", str(cls.model_directory)))
        if not directory.is_absolute():
            directory = PROJECT_ROOT / directory
        settings = cls(
            directory.resolve(), int(os.getenv("MODEL_THREADS", "6")),
            int(os.getenv("MODEL_BATCH_SIZE", "2")), int(os.getenv("MODEL_QUEUE_SIZE", "8")),
            float(os.getenv("MODEL_MAX_REQUEST_SECONDS", "10")),
        )
        if not math.isfinite(settings.max_request_seconds) or min(settings.threads, settings.batch_size, settings.queue_size,
               settings.max_request_seconds) <= 0:
            raise ValueError("Model limits must be positive")
        return settings


def create_app(settings=None, engine_factory=None):
    settings = settings or Settings.environment()

    def load():
        if engine_factory is not None:
            return engine_factory()
        from .engine import Engine
        return Engine(settings.model_directory, settings.threads, settings.batch_size)

    async def consume(app):
        while True:
            groups, deadline, future, submitted = await app.state.queue.get()
            try:
                if future.cancelled() or time.monotonic() >= deadline:
                    if not future.done():
                        future.set_exception(TimeoutError())
                    continue
                # A single consumer owns the model even if the HTTP caller times out.
                # Cancelling a waiter must never release the model to another request.
                began = time.monotonic()
                results = await asyncio.to_thread(app.state.engine.predict, groups, deadline)
                timings = {"queue_ms": (began - submitted) * 1000,
                           "inference_ms": (time.monotonic() - began) * 1000}
                log.info(json.dumps({"stage": "joint", "groups": len(groups),
                                     "selected": sum(row.get("raw_decision") == "SELECT" for row in results),
                                     "none": sum(row.get("raw_decision") == "NONE" for row in results),
                                     **timings}))
                if not future.done():
                    future.set_result((results, timings))
            except Exception:  # noqa: BLE001 - isolate failed jobs without exposing business input
                log.error("Joint inference failed", exc_info=False)
                if not future.done():
                    future.set_exception(RuntimeError("Inference failed"))

    @asynccontextmanager
    async def lifespan(app):
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        log.setLevel(logging.INFO)
        app.state.ready = False
        loading_started = time.monotonic()
        log.info(json.dumps({"stage": "model_loading", "threads": settings.threads,
                             "batch_size": settings.batch_size}))
        app.state.engine = await asyncio.to_thread(load)
        manifest = app.state.engine.manifest
        log.info(json.dumps({"stage": "model_loaded", "model_id": manifest["model_id"],
                             "load_ms": (time.monotonic() - loading_started) * 1000}))
        warmup_started = time.monotonic()
        await asyncio.to_thread(app.state.engine.warmup)
        log.info(json.dumps({"stage": "model_ready", "model_id": manifest["model_id"],
                             "checkpoint_sha256": manifest["files"]["matcher.pt"]["sha256"],
                             "warmup_ms": (time.monotonic() - warmup_started) * 1000}))
        app.state.queue = PendingQueue(maxsize=settings.queue_size)
        consumer = asyncio.create_task(consume(app))
        app.state.ready = True
        try:
            yield
        finally:
            app.state.ready = False
            consumer.cancel()
            try:
                await consumer
            except asyncio.CancelledError:
                pass

    app = FastAPI(title="Material joint matcher", version="1", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        # Validation output must not echo invoice/product text or IDs.
        return JSONResponse(status_code=422, content={"error": "Invalid joint-match request"})

    @app.middleware("http")
    async def limit_body(request, call_next):
        if request.method == "POST":
            length = request.headers.get("content-length")
            if length is None:
                return JSONResponse(status_code=411, content={"error": "Content-Length required"})
            if not length.isdigit() or int(length) > 1024 * 1024:
                return JSONResponse(status_code=413, content={"error": "Request too large"})
        return await call_next(request)

    @app.get("/health/live")
    async def live():
        return {"status": "UP"}

    @app.get("/health/ready")
    async def ready():
        if not getattr(app.state, "ready", False):
            raise HTTPException(503, "Model not ready")
        manifest = app.state.engine.manifest
        return {"status": "READY", "model_id": manifest["model_id"],
                "checkpoint_sha256": manifest["files"]["matcher.pt"]["sha256"]}

    @app.post("/v1/joint-match")
    async def match(batch: BatchRequest, request: Request):
        if not getattr(app.state, "ready", False):
            raise HTTPException(503, "Model not ready")
        try:
            requested = float(request.headers.get("x-request-timeout-ms", "10000")) / 1000
            if not math.isfinite(requested) or requested <= 0:
                raise ValueError()
            budget = min(settings.max_request_seconds, requested)
        except ValueError:
            raise HTTPException(400, "Invalid request deadline") from None
        deadline = time.monotonic() + budget
        future = asyncio.get_running_loop().create_future()
        job = (batch.groups, deadline, future, time.monotonic())
        try:
            app.state.queue.put_nowait(job)
        except asyncio.QueueFull:
            raise HTTPException(429, "Model queue full") from None
        log.info(json.dumps({"stage": "joint_request", "groups": len(batch.groups),
                             "timeout_ms": budget * 1000, "queue_depth": app.state.queue.qsize()}))
        disconnected = asyncio.create_task(wait_for_disconnect(request))
        try:
            done, _ = await asyncio.wait({future, disconnected}, timeout=budget,
                                         return_when=asyncio.FIRST_COMPLETED)
            if future in done:
                results, timings = future.result()
            elif disconnected in done:
                future.cancel()
                raise HTTPException(499, "Client disconnected")
            else:
                raise TimeoutError()
        except TimeoutError:
            future.cancel()
            raise HTTPException(504, "Model deadline exceeded") from None
        except asyncio.CancelledError:
            future.cancel()
            raise
        except RuntimeError:
            raise HTTPException(503, "Model inference unavailable") from None
        finally:
            disconnected.cancel()
            await asyncio.gather(disconnected, return_exceptions=True)
            if future.cancelled():
                app.state.queue.remove(job)
        return {"schema_version": SCHEMA, "results": results, "timings": timings}

    return app


app = create_app()
