import asyncio
import json
import logging
import math
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .contract import SCHEMA, BatchRequest

log = logging.getLogger("joint_matcher")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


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
                log.info(json.dumps({"stage": "joint", "groups": len(groups), **timings}))
                if not future.done():
                    future.set_result((results, timings))
            except Exception:  # noqa: BLE001 - isolate failed jobs without exposing business input
                log.error("Joint inference failed", exc_info=False)
                if not future.done():
                    future.set_exception(RuntimeError("Inference failed"))
            finally:
                app.state.queue.task_done()

    @asynccontextmanager
    async def lifespan(app):
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        app.state.ready = False
        app.state.engine = await asyncio.to_thread(load)
        await asyncio.to_thread(app.state.engine.warmup)
        app.state.queue = asyncio.Queue(maxsize=settings.queue_size)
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
        try:
            app.state.queue.put_nowait((batch.groups, deadline, future, time.monotonic()))
        except asyncio.QueueFull:
            raise HTTPException(429, "Model queue full") from None
        try:
            results, timings = await asyncio.wait_for(asyncio.shield(future), budget)
        except TimeoutError:
            future.cancel()
            raise HTTPException(504, "Model deadline exceeded") from None
        except asyncio.CancelledError:
            future.cancel()
            raise
        except RuntimeError:
            raise HTTPException(503, "Model inference unavailable") from None
        return {"schema_version": SCHEMA, "results": results, "timings": timings}

    return app


app = create_app()
