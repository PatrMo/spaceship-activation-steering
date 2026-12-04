"""Stateful Modal GPU ASGI server for Spaceship real-time runtime neuron activation steering.

Deploy:
  STEERING_API_KEY="your-key" modal deploy modal_app/serve.py
  # or without auth for quick local testing:
  modal deploy modal_app/serve.py
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import sys
import threading
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modal_app.common import (
    CONTAINER_CPU,
    CONTAINER_MEMORY,
    DEFAULT_DEVICE,
    DEFAULT_DTYPE,
    DEFAULT_GAIN,
    DEFAULT_MANIPULATION,
    DEFAULT_MODE,
    DEFAULT_MODEL,
    HF_MOUNT,
    MIN_CONTAINERS,
    MODAL_GPU,
    NEURON_MOUNT,
    SCALEDOWN_WINDOW,
    app,
    hf_volume,
    modal_secrets,
    neuron_volume,
)


@app.cls(
    gpu=MODAL_GPU,
    cpu=CONTAINER_CPU,
    memory=CONTAINER_MEMORY,
    volumes={HF_MOUNT: hf_volume, NEURON_MOUNT: neuron_volume},
    secrets=modal_secrets(),
    min_containers=MIN_CONTAINERS,
    max_containers=1,
    scaledown_window=SCALEDOWN_WINDOW,
    timeout=600,
)
@modal.concurrent(max_inputs=32)
class SteeringServer:
    @modal.enter()
    def startup(self) -> None:
        from engine import Engine
        from hooked_model import HookedModel
        from identify import VectorBank
        from neurons import NeuronBank

        hf_volume.reload()
        neuron_volume.reload()

        model_name = os.environ.get("SPACESHIP_MODEL", DEFAULT_MODEL)
        dtype = os.environ.get("SPACESHIP_DTYPE", DEFAULT_DTYPE)
        mode = os.environ.get("SPACESHIP_MODE", DEFAULT_MODE)
        manipulation = os.environ.get("SPACESHIP_MANIPULATION", DEFAULT_MANIPULATION)
        gain = float(os.environ.get("SPACESHIP_GAIN", str(DEFAULT_GAIN)))

        print(f"[startup] loading {model_name} ({dtype}) on {DEFAULT_DEVICE} mode={mode} manipulation={manipulation}", flush=True)
        self.model = HookedModel(model_name, device=DEFAULT_DEVICE, dtype=dtype)
        self.neuron_bank = NeuronBank(self.model, directory=Path(NEURON_MOUNT), batch_size=8)
        self.vector_bank = VectorBank(self.model, directory=Path(NEURON_MOUNT) / "residual")

        loaded = self.neuron_bank.load_all_cached()
        print(f"[startup] loaded {loaded} cached neuron dimensions from {self.neuron_bank.directory}", flush=True)
        if mode == "neuron" and loaded == 0:
            print("[startup] no cached neurons on volume yet; running initial discovery...", flush=True)
            self.neuron_bank.discover_all(run_benchmark=False, run_interference=False)
            neuron_volume.commit()
            hf_volume.commit()

        self.engine = Engine(
            self.model,
            neuron_bank=self.neuron_bank,
            vector_bank=self.vector_bank,
            gain=gain,
            mode=mode,
            manipulation=manipulation,
        )
        self.model.warmup()
        self.api_key = os.environ.get("STEERING_API_KEY", "").strip() or None
        if not self.api_key:
            print("[startup] WARNING: STEERING_API_KEY not set; endpoints are unauthenticated", flush=True)
        print(f"[startup] ready: {self.engine.health()}", flush=True)

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse, StreamingResponse

        api = FastAPI(title="Spaceship Runtime Neuron Steering Service")
        api.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Authorization"],
        )

        @api.middleware("http")
        async def add_pna_and_auth(request: Request, call_next):
            if request.method == "OPTIONS":
                response = await call_next(request)
                response.headers["Access-Control-Allow-Private-Network"] = "true"
                return response
            if self.api_key and request.url.path != "/health":
                header = request.headers.get("Authorization") or ""
                if not hmac.compare_digest(header, f"Bearer {self.api_key}"):
                    return JSONResponse(
                        status_code=401,
                        content={"error": "missing or wrong API key"},
                        headers={
                            "Access-Control-Allow-Origin": "*",
                            "Access-Control-Allow-Private-Network": "true",
                        },
                    )
            response = await call_next(request)
            response.headers["Access-Control-Allow-Private-Network"] = "true"
            return response

        @api.get("/health")
        async def health():
            return self.engine.health()

        @api.get("/vectors")
        async def vectors():
            return {"vectors": self.engine.vectors()}

        @api.get("/neurons")
        async def neurons():
            return self.engine.neurons()

        @api.get("/report")
        async def report():
            if self.neuron_bank.directory:
                path = self.neuron_bank.directory / "report.json"
                if path.exists():
                    return json.loads(path.read_text())
            raise HTTPException(status_code=404, detail="no discovery report found; run modal_app/identify_neurons.py")

        @api.post("/dimensions")
        async def dimensions(request: Request):
            body = await request.json()
            offered = self.engine.dimensions(body.get("taken", []))
            threading.Thread(target=self.engine.prepare, args=(offered,), daemon=True).start()
            return {"dimensions": offered}

        @api.post("/complete")
        async def complete(request: Request):
            body = await request.json()
            prefix = body.get("prefix", "")
            leads = body.get("leads", [])
            controls = body.get("controls", [])

            # Preempt any in-flight generation immediately on the asyncio event loop before queuing GPU work.
            epoch = self.engine.bump_epoch()
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, object]] = asyncio.Queue()
            cancelled = threading.Event()

            def worker() -> None:
                try:
                    for chunk in self.engine.complete(prefix, leads, controls, epoch=epoch, is_cancelled=cancelled.is_set):
                        if cancelled.is_set():
                            break
                        loop.call_soon_threadsafe(queue.put_nowait, ("chunk", chunk))
                except Exception as error:
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", error))
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

            threading.Thread(target=worker, daemon=True).start()

            async def stream():
                try:
                    while True:
                        if await request.is_disconnected():
                            cancelled.set()
                            break
                        try:
                            kind, payload = await asyncio.wait_for(queue.get(), timeout=0.05)
                        except asyncio.TimeoutError:
                            continue
                        if kind == "chunk":
                            yield str(payload).encode("utf-8")
                        elif kind == "error":
                            raise payload  # type: ignore[misc]
                        else:
                            break
                finally:
                    cancelled.set()

            return StreamingResponse(
                stream(),
                media_type="text/plain; charset=utf-8",
                headers={"Cache-Control": "no-store"},
            )

        @api.post("/realize")
        async def realize(request: Request):
            body = await request.json()
            realizations = await asyncio.to_thread(
                self.engine.realize,
                body.get("context", ""),
                body["sentences"],
                body["asked"],
                body["control"],
            )
            return {"realizations": realizations}

        @api.post("/attention")
        async def attention(request: Request):
            body = await request.json()
            boxes = await asyncio.to_thread(self.engine.attention_boxes, body.get("text", ""))
            return {"boxes": boxes}

        @api.post("/influence")
        async def influence(request: Request):
            body = await request.json()
            influences = await asyncio.to_thread(self.engine.influence, body.get("sentences", []), body.get("focus", {}))
            return {"influences": influences}

        @api.post("/relevance")
        async def relevance(request: Request):
            body = await request.json()
            relevances = await asyncio.to_thread(
                self.engine.relevance,
                body.get("story", ""),
                body.get("tip", ""),
                body.get("leads", []),
            )
            return {"relevances": relevances}

        return api
