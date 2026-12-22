"""A tiny Anthropic Messages API look-alike on 127.0.0.1, for tests that must exercise the real SDK client.

It serves POST /v1/messages (a plain JSON message, or a server-sent-event stream when the request asks for one) and
GET /v1/models/{id}. Every messages request body is recorded so tests can inspect exactly what reached the "API". The
test scripts what the next requests get through `scripted_outcomes`; an empty queue answers normally.

Outcomes: "normal", "refusal", "max_tokens", "stop:<reason>" (the normal answer with that stop reason), "400", "401", "429" (with `retry_after_seconds`), "529", "drop" (the connection
is closed without any response), and the server-side fallback: "fallback" (the requested model declines with
`refusal_category` before any output and `fallback_model` answers), "fallback_mid_stream" (the requested model
writes part of the answer, declines, and `fallback_model` continues it), "fallback_refusal" (both decline). A
fallback outcome is only honoured when the request asked for `fallbacks`; otherwise it is a plain refusal. Model lookups have their own queue, `scripted_model_lookup_outcomes` ("normal",
"401").
"""

from __future__ import annotations

import itertools
import json
import socket
import threading
import urllib.parse
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

from paperwatch.roles.healthcheck import HEALTHCHECK_EXPECTED_FINAL_ANSWER

TRUNCATED_ANSWER_TEXT = '{"status": "rea'
DEFAULT_USAGE = {
    "input_tokens": 120,
    "output_tokens": 40,
    "cache_read_input_tokens": 30,
    "cache_creation_input_tokens": 10,
}
ERROR_BODY_BY_STATUS: dict[str, tuple[int, str, str]] = {
    "400": (400, "invalid_request_error", "the request is not valid"),
    "401": (401, "authentication_error", "invalid x-api-key"),
    "429": (429, "rate_limit_error", "rate limit reached"),
    "529": (529, "overloaded_error", "Overloaded"),
}


def default_answer_for_request(request_body: dict[str, Any]) -> str:
    return HEALTHCHECK_EXPECTED_FINAL_ANSWER


class FakeAnthropicServer:
    def __init__(self, choose_final_answer: Callable[[dict[str, Any]], str] = default_answer_for_request) -> None:
        self._choose_final_answer = choose_final_answer
        self.received_message_requests: list[dict[str, Any]] = []
        self.received_message_request_api_keys: list[str | None] = []  # the credential header of each request
        self.received_model_lookup_paths: list[str] = []
        self.scripted_outcomes: list[str] = []
        self.scripted_model_lookup_outcomes: list[str] = []
        self.received_message_request_betas: list[str | None] = []  # the anthropic-beta header of each request
        self.refusal_category: str | None = "cyber"
        self.fallback_model = "claude-opus-4-8"
        self.declined_attempt_usage: dict[str, int] = {
            "input_tokens": 500,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }
        self.retry_after_seconds: float = 120
        self.include_thinking = False
        self.usage: dict[str, int] = dict(DEFAULT_USAGE)
        self.model_limits: dict[str, int] = {"max_input_tokens": 1_000_000, "max_tokens": 128_000}
        self.batches: dict[str, dict[str, Any]] = {}  # by batch id, in creation order
        self.received_batch_creations: list[dict[str, Any]] = []
        self.received_batch_paths: list[str] = []
        self.hold_batches_open = False
        self.batch_outcome_for: Callable[[dict[str, Any]], str] = lambda params: "succeeded"
        self.scripted_batch_create_outcomes: list[str] = []
        self._batch_numbers = itertools.count(1)
        self._http_server: ThreadingHTTPServer | None = None
        self._server_thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        assert self._http_server is not None
        return self._http_server.server_address[1]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> Self:
        fake_server = self

        class RequestHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.startswith("/v1/messages/batches"):
                    fake_server.received_batch_paths.append(self.path)
                    self._serve_batch_get()
                    return
                prefix = "/v1/models/"
                if not self.path.startswith(prefix):
                    self._send_json(404, {"type": "error", "error": {"type": "not_found_error", "message": "no"}})
                    return
                model_id = self.path.removeprefix(prefix)
                fake_server.received_model_lookup_paths.append(self.path)
                outcome = (
                    fake_server.scripted_model_lookup_outcomes.pop(0)
                    if fake_server.scripted_model_lookup_outcomes
                    else "normal"
                )
                if outcome in ERROR_BODY_BY_STATUS:
                    self._send_error_outcome(outcome)
                    return
                self._send_json(
                    200,
                    {
                        "type": "model",
                        "id": model_id,
                        "display_name": model_id,
                        "created_at": "2026-01-01T00:00:00Z",
                        **fake_server.model_limits,
                    },
                )

            def _serve_batch_get(self) -> None:
                path, _, query = self.path.partition("?")
                parts = path.removeprefix("/v1/messages/batches").strip("/").split("/")
                if parts == [""]:
                    self._send_json(200, fake_server._batch_list_page(urllib.parse.parse_qs(query)))
                    return
                batch = fake_server.batches.get(parts[0])
                if batch is None:
                    self._send_json(404, {"type": "error", "error": {"type": "not_found_error", "message": "no"}})
                    return
                if len(parts) == 1:
                    self._send_json(200, fake_server._batch_object(batch))
                    return
                body = "".join(json.dumps(line) + "\n" for line in batch["results"]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-jsonl")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _serve_batch_post(self, request_body: dict[str, Any]) -> None:
                fake_server.received_batch_paths.append(self.path)
                if self.path.endswith("/cancel"):
                    batch_id = self.path.removeprefix("/v1/messages/batches/").removesuffix("/cancel")
                    batch = fake_server.batches[batch_id]
                    fake_server._end_batch(batch, forced_outcome="canceled")
                    self._send_json(200, fake_server._batch_object(batch))
                    return
                outcome = (
                    fake_server.scripted_batch_create_outcomes.pop(0)
                    if fake_server.scripted_batch_create_outcomes
                    else "normal"
                )
                if outcome in ERROR_BODY_BY_STATUS:
                    self._send_error_outcome(outcome)
                    return
                if outcome == "drop_before_create":
                    self._drop_connection()
                    return
                fake_server.received_batch_creations.append(request_body)
                batch = fake_server._create_batch(request_body["requests"])
                if outcome == "drop_after_create":
                    self._drop_connection()
                    return
                self._send_json(200, fake_server._batch_object(batch))

            def _drop_connection(self) -> None:
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)

            def do_POST(self) -> None:
                request_body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.startswith("/v1/messages/batches"):
                    self._serve_batch_post(request_body)
                    return
                if self.path != "/v1/messages":
                    self._send_json(404, {"type": "error", "error": {"type": "not_found_error", "message": "no"}})
                    return
                fake_server.received_message_requests.append(request_body)
                fake_server.received_message_request_api_keys.append(self._presented_api_key())
                fake_server.received_message_request_betas.append(self.headers.get("anthropic-beta"))
                outcome = fake_server.scripted_outcomes.pop(0) if fake_server.scripted_outcomes else "normal"
                if outcome == "drop":
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                if outcome in ERROR_BODY_BY_STATUS:
                    self._send_error_outcome(outcome)
                    return
                message = fake_server._build_message(outcome, request_body)
                if request_body.get("stream"):
                    self._send_event_stream(message)
                else:
                    self._send_json(200, message)

            def _presented_api_key(self) -> str | None:
                """The key the client sent: in x-api-key, or as a bearer token (what this SDK version uses)."""
                api_key_header = self.headers.get("x-api-key")
                if api_key_header:
                    return str(api_key_header)
                authorization = self.headers.get("authorization") or ""
                return authorization.removeprefix("Bearer ") if authorization.startswith("Bearer ") else None

            def _send_error_outcome(self, outcome: str) -> None:
                status_code, error_type, error_message = ERROR_BODY_BY_STATUS[outcome]
                extra_headers = {"retry-after": str(fake_server.retry_after_seconds)} if outcome == "429" else {}
                self._send_json(
                    status_code,
                    {"type": "error", "error": {"type": error_type, "message": error_message}},
                    extra_headers,
                )

            def _send_json(
                self, status_code: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None
            ) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for header_name, header_value in (extra_headers or {}).items():
                    self.send_header(header_name, header_value)
                self.end_headers()
                self.wfile.write(body)

            def _send_event_stream(self, message: dict[str, Any]) -> None:
                events = fake_server._stream_events(message)
                body = b"".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *arguments: Any) -> None:
                pass  # keep test output quiet

        self._http_server = ThreadingHTTPServer(("127.0.0.1", 0), RequestHandler)
        self._server_thread = threading.Thread(
            target=self._http_server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._server_thread.start()
        return self

    def __exit__(self, *exception_info: object) -> None:
        assert self._http_server is not None
        self._http_server.shutdown()
        self._http_server.server_close()

    # ---- Message Batches ----------------------------------------------------------------------------------------------

    def _create_batch(self, requests: list[dict[str, Any]]) -> dict[str, Any]:
        batch_id = f"msgbatch_fake_{next(self._batch_numbers):04d}"
        created_at = datetime.now(UTC)
        batch: dict[str, Any] = {
            "id": batch_id,
            "requests": requests,
            "created_at": created_at,
            "processing_status": "in_progress",
            "ended_at": None,
            "results": [],
        }
        self.batches[batch_id] = batch
        if not self.hold_batches_open:
            self._end_batch(batch)
        return batch

    def end_open_batches(self) -> None:
        for batch in self.batches.values():
            if batch["processing_status"] != "ended":
                self._end_batch(batch)

    def expire_open_batches(self) -> None:
        for batch in self.batches.values():
            if batch["processing_status"] != "ended":
                self._end_batch(batch, forced_outcome="expired")

    def _end_batch(self, batch: dict[str, Any], forced_outcome: str | None = None) -> None:
        batch["results"] = [
            {"custom_id": request["custom_id"], "result": self._batch_result(forced_outcome, request["params"])}
            for request in reversed(batch["requests"])  # results come in any order
        ]
        batch["processing_status"] = "ended"
        batch["ended_at"] = datetime.now(UTC)

    def _batch_result(self, forced_outcome: str | None, params: dict[str, Any]) -> dict[str, Any]:
        outcome = forced_outcome or self.batch_outcome_for(params)
        if outcome in ("succeeded", "refusal") or outcome.startswith("stop:"):
            message = self._build_message("normal" if outcome == "succeeded" else outcome, params)
            return {"type": "succeeded", "message": message}
        if outcome == "errored":
            return {
                "type": "errored",
                "error": {"type": "error", "error": {"type": "invalid_request_error", "message": "bad request"}},
            }
        return {"type": outcome}

    def _batch_object(self, batch: dict[str, Any]) -> dict[str, Any]:
        counts = {"processing": 0, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0}
        if batch["processing_status"] == "ended":
            for line in batch["results"]:
                counts[line["result"]["type"]] += 1
        else:
            counts["processing"] = len(batch["requests"])

        def timestamp(moment: datetime | None) -> str | None:
            return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ") if moment else None

        return {
            "id": batch["id"],
            "type": "message_batch",
            "processing_status": batch["processing_status"],
            "request_counts": counts,
            "created_at": timestamp(batch["created_at"]),
            "expires_at": timestamp(batch["created_at"] + timedelta(hours=24)),
            "ended_at": timestamp(batch["ended_at"]),
            "archived_at": None,
            "cancel_initiated_at": None,
            "results_url": (
                f"{self.base_url}/v1/messages/batches/{batch['id']}/results"
                if batch["processing_status"] == "ended"
                else None
            ),
        }

    def _batch_list_page(self, query: dict[str, list[str]]) -> dict[str, Any]:
        newest_first = [self._batch_object(batch) for batch in reversed(list(self.batches.values()))]
        if "after_id" in query:
            ids = [batch["id"] for batch in newest_first]
            newest_first = newest_first[ids.index(query["after_id"][0]) + 1 :]
        page = newest_first[: int(query.get("limit", ["20"])[0])]
        return {
            "data": page,
            "has_more": len(page) < len(newest_first),
            "first_id": page[0]["id"] if page else None,
            "last_id": page[-1]["id"] if page else None,
        }

    def _build_message(self, outcome: str, request_body: dict[str, Any]) -> dict[str, Any]:
        if outcome.startswith("fallback"):
            if request_body.get("fallbacks") == "default":
                return self._build_fallback_message(outcome, request_body)
            outcome = "refusal"
        stop_reason = "end_turn"
        stop_details: dict[str, Any] | None = None
        answer_text = self._choose_final_answer(request_body)
        if outcome == "refusal":
            stop_reason = "refusal"
            stop_details = {"type": "refusal", "category": self.refusal_category, "explanation": None}
            answer_text = ""
        elif outcome == "max_tokens":
            stop_reason = "max_tokens"
            answer_text = TRUNCATED_ANSWER_TEXT
        elif outcome.startswith("stop:"):  # any stop reason, with whatever text had been written
            stop_reason = outcome.removeprefix("stop:")
        content: list[dict[str, Any]] = []
        if self.include_thinking:
            content.append({"type": "thinking", "thinking": "(fake reasoning)", "signature": "x"})
        content.append({"type": "text", "text": answer_text})
        message: dict[str, Any] = {
            "id": "msg_fake",
            "type": "message",
            "role": "assistant",
            "model": request_body["model"],
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": dict(self.usage),
        }
        if stop_details is not None:
            message["stop_details"] = stop_details
        return message

    def _build_fallback_message(self, outcome: str, request_body: dict[str, Any]) -> dict[str, Any]:
        """The documented shape: the answering model on top, a `fallback` block at the handover, and one
        `usage.iterations` entry per attempt (`message` for the declined one, `fallback_message` for the last)."""
        requested_model = request_body["model"]
        answer_text = self._choose_final_answer(request_body)
        handover = {
            "type": "fallback",
            "from": {"model": requested_model},
            "to": {"model": self.fallback_model},
            "trigger": {"type": "refusal", "category": self.refusal_category},
        }
        content: list[dict[str, Any]]
        if outcome == "fallback_mid_stream":
            split_at = len(answer_text) // 2
            content = [
                {"type": "text", "text": answer_text[:split_at]},
                handover,
                {"type": "text", "text": answer_text[split_at:]},
            ]
        elif outcome == "fallback_refusal":
            content = [handover]
        else:
            content = [handover, {"type": "text", "text": answer_text}]
        final_refusal = outcome == "fallback_refusal"
        message: dict[str, Any] = {
            "id": "msg_fake_fallback",
            "type": "message",
            "role": "assistant",
            # Before any output the response names the answering model; after a mid-stream handover the stream's
            # message_start already named the requested one.
            "model": requested_model if outcome == "fallback_mid_stream" else self.fallback_model,
            "content": content,
            "stop_reason": "refusal" if final_refusal else "end_turn",
            "stop_sequence": None,
            "usage": {
                **self.usage,
                "iterations": [
                    {"type": "message", "model": requested_model, **self.declined_attempt_usage},
                    {"type": "fallback_message", "model": self.fallback_model, **self.usage},
                ],
            },
        }
        if final_refusal:
            message["stop_details"] = {"type": "refusal", "category": self.refusal_category, "explanation": None}
        return message

    @staticmethod
    def _stream_events(message: dict[str, Any]) -> list[dict[str, Any]]:
        usage = message["usage"]
        events: list[dict[str, Any]] = [
            {
                "type": "message_start",
                "message": {
                    **message,
                    "content": [],
                    "stop_reason": None,
                    "stop_details": None,
                    "usage": {
                        key: value for key, value in {**usage, "output_tokens": 1}.items() if key != "iterations"
                    },
                },
            }
        ]
        for index, block in enumerate(message["content"]):
            if block["type"] == "fallback":  # no deltas: the whole block arrives with content_block_start
                start_block, deltas = block, []
            elif block["type"] == "thinking":
                start_block = {"type": "thinking", "thinking": "", "signature": ""}
                deltas = [
                    {"type": "thinking_delta", "thinking": block["thinking"]},
                    {"type": "signature_delta", "signature": block["signature"]},
                ]
            else:
                start_block = {"type": "text", "text": ""}
                deltas = [{"type": "text_delta", "text": block["text"]}] if block["text"] else []
            events.append({"type": "content_block_start", "index": index, "content_block": start_block})
            events.extend({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas)
            events.append({"type": "content_block_stop", "index": index})
        events.append(
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": message["stop_reason"],
                    "stop_sequence": None,
                    "stop_details": message.get("stop_details"),
                },
                "usage": {
                    "output_tokens": usage["output_tokens"],
                    **({"iterations": usage["iterations"]} if "iterations" in usage else {}),
                },
            }
        )
        events.append({"type": "message_stop"})
        return events
