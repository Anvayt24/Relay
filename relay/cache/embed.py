"""Prompt embeddings, computed locally and off the event loop.

An embedding turns a prompt into a vector so that *similar prompts are near each other*. The
semantic cache looks for a stored prompt close enough to the new one; the router
uses the same vector as a feature. It is computed **once per request** and kept on the
context, so the router doesn't pay for it again.

Inference is CPU-bound, so it runs in a thread pool: running it on the event loop would stall
every other request for the milliseconds it takes, which is exactly what "no blocking calls in
the request path" forbids. (ONNX Runtime releases the GIL during inference, so the threads
really run in parallel with the loop.)

Two implementations:
- ``FastEmbedder``: ``BAAI/bge-small-en-v1.5`` through fastembed (ONNX), L2-normalized.
- ``HashEmbedder``: a deterministic fake for tests: hashes word n-grams into a fixed-size
  vector. Similar texts share n-grams and so end up near each other, which is enough to
  exercise the cache logic without a model download.

Vectors are L2-normalized, so cosine similarity is a dot product.
"""

import asyncio
import hashlib
import itertools
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

logger = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384
# How many embeddings run at once (the executor's threads), and how many may be queued or
# running in total before a new one is refused at once.
THREADS = 2
MAX_IN_FLIGHT = 16
# After this long with no embedding, run a throwaway one so the model stays warm. Measured on
# the real stack: after about a minute idle the next embedding took longer than the router's
# 0.5 s timeout (the model had gone cold again), while gaps of 20 s were always fast.
KEEP_WARM_S = 15.0


class EmbedderBusy(RuntimeError):
    """Too many embeddings already queued: refused at once instead of joining the backlog."""


class Embedder(Protocol):
    name: str
    dimensions: int

    @property
    def ready(self) -> bool: ...

    async def embed(self, text: str) -> list[float]: ...


def normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


class HashEmbedder:
    """Feature hashing of word unigrams and bigrams. Not semantic, but similar word sets
    give similar vectors, which is all the cache tests need."""

    name = "hash-embedder"
    dimensions = DIMENSIONS
    ready = True

    async def embed(self, text: str) -> list[float]:
        words = text.lower().split()
        grams = words + [f"{a} {b}" for a, b in itertools.pairwise(words)]
        vec = [0.0] * self.dimensions
        for gram in grams:
            h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "big")
            vec[h % self.dimensions] += 1.0 if (h >> 63) & 1 else -1.0
        return normalize(vec)


class FastEmbedder:
    name = MODEL_NAME
    dimensions = DIMENSIONS

    def __init__(self, *, onnx_threads: int = 1) -> None:
        # `onnx_threads`: how many threads ONNX Runtime uses *inside* one embedding. It defaults
        # to ALL visible cores, and in a container limited to 2 CPUs on a 12-core host that
        # means 12 threads fighting over 2: measured 121 ms of CPU per short prompt, against
        # 12 ms with one thread. Keep it at 1 and scale with THREADS or more worker processes.
        self._onnx_threads = onnx_threads
        self._model: Any = None  # loaded in start(); a failure there disables the cache
        self._pool = ThreadPoolExecutor(max_workers=THREADS, thread_name_prefix="embed")
        # Jobs submitted and not yet finished. A caller's timeout cancels its await, not the
        # thread already running the job, so without a cap a slow spell builds a backlog in
        # which every later embedding times out too (found in review).
        self._in_flight = 0
        self._last_used = 0.0  # time.monotonic() of the last real embedding

    @property
    def ready(self) -> bool:
        return self._model is not None

    async def start(self) -> None:
        """Load the model (downloads it on first use). Raises if it can't be loaded."""
        loop = asyncio.get_running_loop()
        model = await loop.run_in_executor(self._pool, self._load)
        # Warm up before declaring ready. The first ONNX inference is much slower than the rest
        # (graph optimization, buffer allocation): measured, it exceeded the router's 0.25 s
        # embedding timeout, so the first request after startup fell back to the strong model.
        # `ready` flips only after this, so nothing ever waits on a cold model.
        await loop.run_in_executor(self._pool, lambda: list(model.embed(["warm up"])))
        self._model = model

    def start_in_background(self) -> asyncio.Task[None]:
        """Load the model without delaying startup, then keep it warm until the task is
        cancelled (the app cancels it at shutdown). Relay must come up fast (health checks
        time out) even if the model is slow to download or missing: until it is ready, the
        semantic layer is simply skipped, and a load failure leaves it off (degradation
        matrix: "embedding model fails to load: semantic cache disabled")."""

        async def load() -> None:
            try:
                await self.start()
                logger.info("embedding model %s loaded", MODEL_NAME)
            except Exception:
                logger.exception("embedding model failed to load: semantic cache disabled")
                return
            await self.keep_warm()

        return asyncio.create_task(load(), name="relay-embedder-load")

    async def keep_warm(self) -> None:
        """Run a throwaway embedding whenever the model has sat idle for ``KEEP_WARM_S``, so
        the first request after a quiet spell isn't the one that pays for a cold model. It
        stays out of the way: it skips while requests are embedding, and it isn't counted
        against ``MAX_IN_FLIGHT``, so it can never make a request see ``EmbedderBusy``."""
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(KEEP_WARM_S)
            idle = time.monotonic() - self._last_used >= KEEP_WARM_S
            if self._model is None or self._in_flight > 0 or not idle:
                continue
            try:
                await loop.run_in_executor(self._pool, self._embed_sync, "keep warm")
            except Exception:  # keeping warm is best effort; requests still work without it
                logger.warning("keep-warm embedding failed", exc_info=True)

    def _load(self) -> Any:
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=MODEL_NAME, threads=self._onnx_threads)

    def _embed_sync(self, text: str) -> list[float]:
        assert self._model is not None
        vec = next(iter(self._model.embed([text])))
        return normalize([float(x) for x in vec])

    async def embed(self, text: str) -> list[float]:
        if self._model is None:
            raise RuntimeError("FastEmbedder.start() was not called")
        if self._in_flight >= MAX_IN_FLIGHT:
            raise EmbedderBusy(f"{self._in_flight} embeddings already in flight")
        loop = asyncio.get_running_loop()
        self._in_flight += 1
        self._last_used = time.monotonic()
        job = self._pool.submit(self._embed_sync, text)
        # Released when the *job* ends (back on the loop's thread), not when the caller stops
        # waiting: that is what makes the cap count real work.
        job.add_done_callback(lambda _: loop.call_soon_threadsafe(self._job_done))
        return await asyncio.wrap_future(job)

    def _job_done(self) -> None:
        self._in_flight -= 1

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Batch embedding, for building the frozen evaluation data."""
        if self._model is None:
            raise RuntimeError("FastEmbedder.start() was not called")
        model = self._model

        def run() -> list[list[float]]:
            return [normalize([float(x) for x in v]) for v in model.embed(texts)]

        return await asyncio.get_running_loop().run_in_executor(self._pool, run)

    async def close(self) -> None:
        self._pool.shutdown(wait=False)
