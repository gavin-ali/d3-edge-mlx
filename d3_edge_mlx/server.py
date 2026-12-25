"""Zero-dependency standard-library HTTP server for d3-edge-mlx.

Endpoints:
- ``GET /health``
- ``GET /v1/models``
- ``POST /v1/systemone``
- ``POST /v1/decisions``
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from ._quant import parse_positive_float_arg, parse_quantize_bits_arg
from .runtime import DEFAULT_BATCH_SIZE, D3EdgeMLX

HEALTH_PATH = "/health"
MODELS_PATH = "/v1/models"
SYSTEM_ONE_PATH = "/v1/systemone"
DECISIONS_PATH = "/v1/decisions"
ROUTES = {
    HEALTH_PATH: "GET",
    MODELS_PATH: "GET",
    SYSTEM_ONE_PATH: "POST",
    DECISIONS_PATH: "POST",
}
ACCEPTED_FIELDS = ("state", "questions", "model", "images")
JSON_TYPE = "application/json"
IDLE_SECONDS = 120


class Refusal(Exception):
    """Request rejected with an HTTP status and a JSON ``{"detail": ...}`` payload."""

    def __init__(
        self,
        status: HTTPStatus,
        detail: Any,
        headers: Optional[dict[str, str]] = None,
    ):
        super().__init__(str(detail))
        self.status = status
        self.detail = detail
        self.headers = headers or {}


class Framing(Exception):
    """Malformed HTTP body framing (bad Content-Length or chunked encoding)."""


def _no_constants(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def _unprocessable(detail: Any) -> Refusal:
    return Refusal(HTTPStatus.UNPROCESSABLE_ENTITY, detail)


class Decider:
    """Thread-safe wrapper around ``D3EdgeMLX`` serializing model execution."""

    def __init__(self, model: D3EdgeMLX):
        self.model = model
        self.turn = threading.Lock()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "model": self.model.model_name,
            "quantize_bits": self.model.quantize_bits,
            "max_input_tokens": self.model.max_length,
            "modalities": list(self.model.modalities),
        }

    def models(self) -> dict[str, Any]:
        return {
            "models": [
                {
                    "name": self.model.model_name,
                    "description": "Typed decisions with a probability for every option (MLX)",
                    "quantize_bits": self.model.quantize_bits,
                    "max_input_tokens": self.model.max_length,
                    "modalities": list(self.model.modalities),
                }
            ]
        }

    def answer(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise _unprocessable(
                'expected a JSON object such as {"questions": {...}, "state": ...}'
            )
        unknown = sorted(set(body) - set(ACCEPTED_FIELDS))
        if unknown:
            raise _unprocessable(
                f"{', '.join(map(repr, unknown))} not understood; accepted fields: {', '.join(ACCEPTED_FIELDS)}"
            )
        questions = body.get("questions")
        if not isinstance(questions, dict) or not questions:
            raise _unprocessable(
                "questions is required: an object mapping one or more question IDs to questions"
            )
        state = body.get("state")
        images = body.get("images")

        with self.turn:
            try:
                prepared = self.model.prepare(state, questions, images=images)
                invalid = {
                    key: err["message"]
                    for key, err in prepared.errors.items()
                    if err.get("error") == "invalid_question"
                }
                if invalid:
                    raise _unprocessable({"invalid_questions": invalid})
                probabilities, tokens = self.model.run(prepared)
                return self.model.respond(prepared, probabilities, tokens)
            except ValueError as exc:
                raise _unprocessable(str(exc)) from exc


class SystemOneServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server with serialized MLX inference."""

    daemon_threads = True
    request_queue_size = 128

    def __init__(self, address: tuple[str, int], decider: Decider):
        super().__init__(address, SystemOneHandler)
        self.decider = decider


class SystemOneHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "d3-edge-mlx-server"
    sys_version = ""
    timeout = IDLE_SECONDS
    disable_nagle_algorithm = True
    default_request_version = "HTTP/1.1"
    error_content_type = "text/plain; charset=utf-8"
    error_message_format = "%(code)d: %(explain)s\n"

    def send_error(
        self,
        code: int,
        message: Optional[str] = None,
        explain: Optional[str] = None,
    ) -> None:
        if code == HTTPStatus.HTTP_VERSION_NOT_SUPPORTED:
            code = HTTPStatus.BAD_REQUEST
        super().send_error(code, message, explain)

    def do_GET(self) -> None:
        self._route("GET")

    def do_POST(self) -> None:
        self._route("POST")

    def do_PUT(self) -> None:
        self._route("PUT")

    def do_PATCH(self) -> None:
        self._route("PATCH")

    def do_DELETE(self) -> None:
        self._route("DELETE")

    def do_OPTIONS(self) -> None:
        self._route("OPTIONS")

    def do_HEAD(self) -> None:
        self._route("HEAD")

    def _route(self, method: str) -> None:
        path, mark, query = self.requestline.split()[1].partition("?")
        try:
            raw = self._read_body()
        except Framing as exc:
            self.close_connection = True
            self._send_text(HTTPStatus.BAD_REQUEST, str(exc))
            return

        try:
            allowed = ROUTES.get(path)
            if allowed is None:
                target = path.rstrip("/")
                if path.endswith("/") and target in ROUTES:
                    self._redirect(target + mark + query)
                    return
                raise Refusal(HTTPStatus.NOT_FOUND, f"nothing is served at {path}")
            if method != allowed:
                raise Refusal(
                    HTTPStatus.METHOD_NOT_ALLOWED,
                    f"{path} answers {allowed} only",
                    {"Allow": allowed},
                )
            decider: Decider = self.server.decider  # type: ignore[attr-defined]
            if path == HEALTH_PATH:
                reply = decider.health()
            elif path == MODELS_PATH:
                reply = decider.models()
            else:
                reply = decider.answer(self._parse_json(raw))
        except Refusal as refusal:
            self._send_json(refusal.status, {"detail": refusal.detail}, refusal.headers)
            return
        except Exception as exc:  # noqa: BLE001
            self.log_error("Request failed: %s: %s", type(exc).__name__, exc)
            self._send_text(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                f"internal server error ({type(exc).__name__})",
            )
            return

        self._send_json(HTTPStatus.OK, reply)

    def _read_body(self) -> bytes:
        coding = self.headers.get("Transfer-Encoding")
        size = self.headers.get("Content-Length")
        if coding is not None:
            if size is not None or coding.strip().lower() != "chunked":
                raise Framing("use either Content-Length or Transfer-Encoding: chunked")
            return self._read_chunks()
        if size is None:
            return b""
        size = size.strip()
        if not size.isdigit():
            raise Framing("Content-Length must be a non-negative integer")
        length = int(size)
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise Framing("connection closed before Content-Length bytes arrived")
        return raw

    def _read_chunks(self) -> bytes:
        parts: list[bytes] = []
        while True:
            line = self.rfile.readline(1 << 16)
            digits = line.split(b";", 1)[0].strip()
            if not digits or any(c not in b"0123456789abcdefABCDEF" for c in digits):
                raise Framing("invalid chunk size header")
            size = int(digits, 16)
            if size == 0:
                while self.rfile.readline(1 << 16) not in (b"\r\n", b"\n", b""):
                    pass
                return b"".join(parts)
            chunk = self.rfile.read(size)
            if len(chunk) != size or self.rfile.readline(3) not in (b"\r\n", b"\n"):
                raise Framing("chunk truncated")
            parts.append(chunk)

    def _parse_json(self, raw: bytes) -> Any:
        try:
            return json.loads(raw, parse_constant=_no_constants)
        except ValueError as exc:
            raise _unprocessable(f"could not read body as JSON ({exc})") from exc

    def _redirect(self, target: str) -> None:
        host = self.headers.get("Host") or "%s:%d" % self.server.server_address[:2]
        self.send_response(HTTPStatus.TEMPORARY_REDIRECT)
        self.send_header("Location", f"http://{host}{target}")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_text(self, status: HTTPStatus, text: str) -> None:
        data = f"{int(status)}: {text}\n".encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _send_json(
        self,
        status: HTTPStatus,
        body: Any,
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        try:
            data = json.dumps(
                body, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode("utf-8")
        except ValueError:
            status = HTTPStatus.INTERNAL_SERVER_ERROR
            headers = None
            data = b'{"detail":"response contains non-JSON numeric values"}'
        self.send_response(status)
        self.send_header("Content-Type", JSON_TYPE)
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)


def serve(
    model: D3EdgeMLX,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> SystemOneServer:
    """Create a bound ``SystemOneServer`` for ``model``."""
    return SystemOneServer((host, port), Decider(model))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve d3-edge-mlx System One decisions over HTTP."
    )
    parser.add_argument(
        "--model-dir",
        default=str(Path.home() / "models" / "d3-edge"),
        help="Path to the local d3-edge checkpoint directory",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument(
        "--quantize-bits",
        type=parse_quantize_bits_arg,
        default=None,
        help="Optional MLX quantization mode (none, 4, 8, or mixed); default BF16",
    )
    parser.add_argument(
        "--temperature",
        type=parse_positive_float_arg,
        default=None,
        help="Optional softmax temperature override (positive float); default from decision_config.json",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Questions per forward pass",
    )
    parser.add_argument(
        "--permutation-average",
        action="store_true",
        help="Average choice probabilities across original and reversed option orders",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip warm-up forward pass before accepting requests",
    )
    parser.add_argument("--name", default=None, help="Override reported model name")
    args = parser.parse_args(argv)

    model = D3EdgeMLX.from_pretrained(
        args.model_dir,
        quantize_bits=args.quantize_bits,
        batch_size=args.batch_size,
        permutation_average=args.permutation_average,
        model_name=args.name,
        temperature=args.temperature,
    )
    if not args.no_warmup:
        model.warmup()

    server = serve(model, args.host, args.port)
    host, port = server.server_address[:2]
    if model.quantize_bits == "mixed":
        precision = "mixed-4+8-bit"
    elif model.quantize_bits is not None:
        precision = f"{model.quantize_bits}-bit"
    else:
        precision = "bf16"
    print(
        f"d3-edge-mlx server ({precision}): {model.model_name} listening on "
        f"http://{host}:{port} ({SYSTEM_ONE_PATH}, {DECISIONS_PATH})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
