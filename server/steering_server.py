"""Serves the steering protocol the app speaks locally, with the standard library only.

  python server/steering_server.py --model Qwen/Qwen2.5-1.5B-Instruct

GET  /health      what is running
GET  /vectors     the vectors/neurons identified so far, and what each does
GET  /neurons     detailed MLP neuron profiles per dimension
POST /dimensions  {text, leads, taken}               -> {dimensions}
POST /complete    {prefix, leads, controls}          -> the continuation, streamed as plain text
POST /realize     {context, sentences, asked, control} -> {realizations: [{index, confidence}]}
POST /attention   {text}                             -> {boxes: [{keyword, before, after}]}
POST /influence   {sentences, focus}                 -> {influences: [{index, strength}]}
POST /relevance   {story, tip, leads}                -> {relevances: [{index, relevance}]}

Set STEERING_API_KEY to require `Authorization: Bearer <key>` on every request.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from catalog import CATALOG
from engine import Engine
from hooked_model import HookedModel
from identify import VectorBank
from neurons import NeuronBank

CLIENT_GONE = (BrokenPipeError, ConnectionAbortedError, ConnectionResetError)


def handler_for(engine: Engine, api_key: str | None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_OPTIONS(self):
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if not self._is_authorized():
                return
            if self.path == "/health":
                self._send_json(200, engine.health())
            elif self.path == "/vectors":
                self._send_json(200, {"vectors": engine.vectors()})
            elif self.path == "/neurons":
                self._send_json(200, engine.neurons())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if not self._is_authorized():
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/complete":
                    self._stream(engine.complete(body.get("prefix", ""), body.get("leads", []), body.get("controls", [])))
                elif self.path == "/dimensions":
                    dimensions = engine.dimensions(body.get("taken", []))
                    threading.Thread(target=engine.prepare, args=(dimensions,), daemon=True).start()
                    self._send_json(200, {"dimensions": dimensions})
                elif self.path == "/realize":
                    realizations = engine.realize(body.get("context", ""), body["sentences"], body["asked"], body["control"])
                    self._send_json(200, {"realizations": realizations})
                elif self.path == "/attention":
                    self._send_json(200, {"boxes": engine.attention_boxes(body.get("text", ""))})
                elif self.path == "/influence":
                    self._send_json(200, {"influences": engine.influence(body.get("sentences", []), body.get("focus", {}))})
                elif self.path == "/relevance":
                    self._send_json(200, {"relevances": engine.relevance(body.get("story", ""), body.get("tip", ""), body.get("leads", []))})
                else:
                    self._send_json(404, {"error": "not found"})
            except CLIENT_GONE:
                pass
            except Exception as error:
                traceback.print_exc()
                self._send_json(500, {"error": str(error)})

        def _stream(self, chunks):
            """Sends the first chunk with the headers, so a failure before any text is still an error response."""
            first = next(chunks, None)
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                if first is not None:
                    self._send_chunk(first)
                    for chunk in chunks:
                        self._send_chunk(chunk)
                self.wfile.write(b"0\r\n\r\n")
            except CLIENT_GONE:
                self.close_connection = True
            except Exception:
                traceback.print_exc()
                self.close_connection = True
            finally:
                chunks.close()

        def _send_chunk(self, text: str):
            data = text.encode()
            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def _send_json(self, status: int, payload: dict):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Private-Network", "true")

        def _is_authorized(self) -> bool:
            if not api_key:
                return True
            header = self.headers.get("Authorization") or ""
            if hmac.compare_digest(header, f"Bearer {api_key}"):
                return True
            self._send_json(401, {"error": "missing or wrong API key"})
            return False

        def log_message(self, format, *args):
            if self.command != "OPTIONS":
                print(f"{self.command} {self.path} {args[1] if len(args) > 1 else ''}", flush=True)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve steered story continuations from a local model.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", help="cuda or cpu; default: cuda when available")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--mode", choices=["neuron", "residual"], default="neuron")
    parser.add_argument("--manipulation", choices=["orthogonalized", "clamped_additive", "additive"], default="orthogonalized")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--gain", type=float, default=1.0, help="multiplies every knob's push")
    parser.add_argument("--layer", type=int, help="steer this block (residual mode only)")
    parser.add_argument("--warm", action="store_true", help="identify the whole catalog before serving")
    arguments = parser.parse_args()

    print(f"loading {arguments.model}", flush=True)
    model = HookedModel(arguments.model, arguments.device, arguments.dtype)
    neuron_bank = NeuronBank(model) if arguments.mode == "neuron" else None
    vector_bank = VectorBank(model, layer=arguments.layer) if arguments.mode == "residual" else None
    engine = Engine(model, neuron_bank=neuron_bank, vector_bank=vector_bank, gain=arguments.gain, mode=arguments.mode, manipulation=arguments.manipulation)
    if arguments.warm:
        print("identifying the catalog", flush=True)
        if neuron_bank is not None:
            neuron_bank.discover_all()
        else:
            engine.prepare([entry["dimension"] for entry in CATALOG])
    server = ThreadingHTTPServer((arguments.host, arguments.port), handler_for(engine, os.environ.get("STEERING_API_KEY")))
    print(f"steering service ready on http://{arguments.host}:{arguments.port} ({model.name} on {model.device}, mode={arguments.mode})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
