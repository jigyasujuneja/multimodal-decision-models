# Copyright 2026 Jigyasu Juneja
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Backend-agnostic adapters and Level-4 Total-Contract Cascade Decision Orchestrator.

Supports:
  1. DgemSystemOneBackend: /v1/systemone parallel masked diffusion endpoints.
  2. GevStudioSystemOneBackend: /api/gev/systemone multi-target decision endpoints.
  3. OpenAILogprobBackend: /v1/chat/completions single-token logprob readout (vLLM, SGLang, OpenAI, Gemma 4)
     with Vision `image_url` blocks, bounded multi-slot concurrency, and zero uniform fallback.
  4. VertexGeminiBackend: Vertex AI generateContent with single-token `[A..Z]` enum binding,
     `responseLogprobs` validation, and zero fabricated fallback distributions.
  5. GeminiDecisionsBackend: Native `/v1beta/decisions` (`CreateDecision`) adapter with
     structured choice, noul, and score log-likelihood decoding.
  6. BlackBoxSampledBackend: Logprob-free multi-sample and verbalized-vote adapter with symmetric
     Dirichlet/Jeffreys prior smoothing and posterior epistemic variance.
  7. MockCallableBackend: Deterministic in-memory adapter for unit testing and offline replay.
  8. CascadeDecisionOrchestrator: Unifies Stage-2A Fast-Exit, Wide-Option Shortlist, Co-Denoised/Causal
     Evidence Slot, Pre-Fusion Split Conformal / RAPS Set-Size Gating, Pre-Gated Bayesian PoE Prior Fusion,
     Layer-5 Guards, Hesitation-Gated Escalation, SHA-256 Content-Addressed Caching, and
     `RETRY_PENDING` / `REJECTED_CONTRACT_VIOLATION` Total Contracts.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Callable, Collection, Mapping, Sequence
import concurrent.futures as cf
import copy
import http.client
import inspect
import json
import math
import os
import random
import re
import ssl
import string
import threading
import time
from typing import Any, Protocol
import urllib.error
import urllib.parse
import urllib.request

from .calibration import MAX_TEMPERATURE, MIN_TEMPERATURE, VALID_PRIOR_GATE_MODES, DomainCompetenceProfile, apply_layer5_deterministic_guards, compute_dawid_skene_poe_weights, inject_evidence_slot, is_uniform_distribution, normalized_entropy, pre_gated_bayesian_poe_fusion, stage2a_fast_exit_gate
from .conformal import compute_bayes_value_of_information, conformal_prediction_set
from .contracts import UNTRUSTED_BOUNDARY_NOTICE, ContentAddressedDecisionCache, DecisionContractError, LogprobAlignmentError, SchemaContractViolationError, UpstreamTransientError, _sanitize_value, compute_decision_cache_key, wrap_untrusted_state
from .shortlist import prune_choice_top_k, shortlist_wide_question, split_identifier_tokens
from .types import DEFAULT_HESITATION_THRESHOLD, MAX_EXTENDED_OPTIONS_PER_SLOT, MAX_OPTIONS_PER_SLOT, UNIVERSAL_256_DECISION_CODES, DecisionQuestion, DecisionResult, DecisionTerminalState, FailureCategory, SlotReadout

OPENAI_MAX_TOP_LOGPROBS = 20
_THINKING_TAG_TOKENS = frozenset({"<think>", "</think>", "<|thought|>", "<thought>", "thought"})


def _logaddexp(log_a: float, log_b: float) -> float:
    """Compute log(exp(log_a) + exp(log_b)) stably without overflow or underflow."""
    if log_a == float("-inf"):
        return log_b
    if log_b == float("-inf"):
        return log_a
    if log_a < log_b:
        log_a, log_b = log_b, log_a
    if math.isinf(log_a):
        return log_a
    return log_a + math.log1p(math.exp(log_b - log_a))


def build_extended_255_code_bijection(
    option_keys: Sequence[str],
    vocab: Collection[str] | None = None,
) -> dict[str, str]:
    """Map up to 256 option keys to single-token uppercase codes (A..Z, AA..PT).

    Follows arXiv:2610.03935 Section 6.1 and DecisionBench 1.0 (imajev-4b / mojev)
    while filtering out rare two-letter pairs (e.g., BQ, CJ, FQ, GZ) that split into
    2 BPE sub-tokens in Qwen3, DeepSeek-V3, Gemma-3, Llama-3.2, or SmolLM2 tokenizers.
    When a custom `vocab` is supplied, dynamically selects single-token codes verified
    to exist in `vocab`.
    """
    keys = [str(k) for k in option_keys]
    if len(keys) < 2:
        raise SchemaContractViolationError(f"question requires >= 2 options, got {len(keys)}")
    if len(keys) > MAX_EXTENDED_OPTIONS_PER_SLOT:
        raise SchemaContractViolationError(
            f"question has {len(keys)} options, exceeding extended single-token ceiling {MAX_EXTENDED_OPTIONS_PER_SLOT}"
        )
    if len(set(keys)) != len(keys):
        raise SchemaContractViolationError("option_keys must not contain duplicate keys")

    if vocab is not None:
        all_candidates = list(string.ascii_uppercase) + [
            a + b for a in string.ascii_uppercase for b in string.ascii_uppercase
        ]
        valid_codes = [c for c in all_candidates if c in vocab]
        if len(valid_codes) < len(keys):
            raise SchemaContractViolationError(
                f"supplied vocabulary contains only {len(valid_codes)} single-token uppercase codes, need {len(keys)}"
            )
        selected_codes = valid_codes[: len(keys)]
    elif len(keys) <= MAX_OPTIONS_PER_SLOT:
        selected_codes = list(string.ascii_uppercase[: len(keys)])
    else:
        selected_codes = list(UNIVERSAL_256_DECISION_CODES[: len(keys)])

    return {selected_codes[i]: keys[i] for i in range(len(keys))}
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_INFERRED_EVIDENCE_LABELS = frozenset({"inferred", "occluded_or_unreadable", "unreadable", "absent"})
_RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_DEFAULT_OOS_KEYS = frozenset({"none_of_the_above", "none_visible", "oos"})
_EXPLICIT_ABSTAIN_ALIASES = frozenset(
    {
        "abstain",
        "insufficient_evidence",
        "none",
        "none_of_the_above",
        "none_visible",
        "oos",
        "out_of_scope",
        "out_of_stock",
        "uncertain",
        "unknown",
    }
)
_ALLOWED_DRAW_META_KEYS = frozenset(
    {"evidence", "evidence_read", "explanation", "rationale", "reasoning"}
)
_CHOICE_ALIAS_KEYS = ("choice", "answer", "selected", "predicted")


CONNECT_TIMEOUT_SECONDS: float = 20.0
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_CREDENTIAL_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-api-key",
        "x-dgem-key",
        "x-dgem-api-key",
        "x-goog-api-key",
    }
)


def parse_url_origin(
    raw_url: str,
    *,
    allow_insecure_http: bool = True,
) -> tuple[str, str, int]:
    """Validate an HTTP(S) URL and return its normalized ``(scheme, hostname, port)`` origin tuple.

    Args:
        raw_url: Target HTTP or HTTPS URL string.
        allow_insecure_http: Whether non-loopback cleartext ``http://`` URLs are permitted.

    Returns:
        Normalized ``(scheme, hostname, port)`` tuple.

    Raises:
        SchemaContractViolationError: If ``raw_url`` contains control chars, userinfo, uses a forbidden scheme, or lacks a host.
    """
    if not isinstance(raw_url, str):
        raise SchemaContractViolationError(f"endpoint URL must be a string, got {raw_url!r}")
    if "\r" in raw_url or "\n" in raw_url or "\x00" in raw_url:
        raise SchemaContractViolationError("endpoint URL must not contain CR, LF, or NUL characters")
    try:
        parsed = urllib.parse.urlparse(raw_url.strip())
        scheme = (parsed.scheme or "").lower()
        hostname = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError as exc:
        raise SchemaContractViolationError(f"invalid endpoint URL {raw_url!r}: {exc}") from exc
    if parsed.username is not None or parsed.password is not None:
        raise SchemaContractViolationError(
            "endpoint URL must not embed userinfo credentials; pass credentials via headers"
        )
    if scheme not in ("http", "https") or not hostname:
        raise SchemaContractViolationError(
            f"endpoint URL must use http:// or https:// with a valid host, got {raw_url!r}"
        )
    if scheme == "http" and not allow_insecure_http and hostname not in _LOOPBACK_HOSTS:
        raise SchemaContractViolationError(
            f"cleartext http:// is restricted to loopback hosts unless allow_insecure_http=True: {raw_url!r}"
        )
    resolved_port = port if port is not None else (443 if scheme == "https" else 80)
    return (scheme, hostname, resolved_port)


def _resolve_chat_completions_url(endpoint_url: str) -> str:
    """Resolve an OpenAI-compatible chat completions URL without doubling ``/v1``."""
    clean = endpoint_url.rstrip("/")
    if clean.endswith("/v1/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def is_raw_predict_endpoint(raw_url: str) -> bool:
    """Return True when ``raw_url`` targets a single-route Vertex ``:rawPredict`` or ``:predict`` endpoint."""
    if not isinstance(raw_url, str):
        return False
    parsed = urllib.parse.urlparse(raw_url.strip())
    path = (parsed.path or "").rstrip("/")
    return path.endswith(":rawPredict") or path.endswith(":predict")


def _validate_http_url(url: str) -> str:
    """Validate that an endpoint URL uses http or https with a non-empty host (blocks file:// SSRF)."""
    parse_url_origin(url)
    return url


def _validate_header_map(headers: Mapping[str, str]) -> dict[str, str]:
    """Validate header names and values against CR/LF/NUL header injection."""
    clean_headers: dict[str, str] = {}
    for raw_name, raw_value in headers.items():
        header_name = str(raw_name)
        header_value = str(raw_value)
        if any(
            ch in header_name or ch in header_value
            for ch in ("\r", "\n", "\x00")
        ):
            raise SchemaContractViolationError(
                f"HTTP header {header_name!r} must not contain CR, LF, or NUL characters"
            )
        clean_headers[header_name] = header_value
    return clean_headers


class _BoundedConnectHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection capping TCP + TLS handshake latency at ``CONNECT_TIMEOUT_SECONDS``."""

    def connect(self) -> None:
        read_timeout = self.timeout
        if isinstance(read_timeout, (int, float)) and math.isfinite(read_timeout):
            self.timeout = min(float(read_timeout), CONNECT_TIMEOUT_SECONDS)
        else:
            self.timeout = CONNECT_TIMEOUT_SECONDS
        try:
            super().connect()
        finally:
            self.timeout = read_timeout
        if self.sock is not None and isinstance(read_timeout, (int, float)):
            self.sock.settimeout(float(read_timeout))


class _BoundedConnectHTTPSHandler(urllib.request.HTTPSHandler):
    """urllib HTTPS handler binding ``_BoundedConnectHTTPSConnection``."""

    def __init__(self, context: ssl.SSLContext | None = None) -> None:
        super().__init__(context=context)
        self._ssl_context = context

    def https_open(self, request: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(
            _BoundedConnectHTTPSConnection,
            request,
            context=self._ssl_context,
        )


class _OriginGuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Preserve 307/308 POST bodies while stripping credentials and blocking HTTPS->HTTP downgrades."""

    def __init__(self, *, allow_insecure_http: bool = True) -> None:
        super().__init__()
        self._allow_insecure_http = bool(allow_insecure_http)

    def redirect_request(
        self,
        request: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        current_origin = parse_url_origin(
            request.full_url, allow_insecure_http=self._allow_insecure_http
        )
        first_origin = getattr(request, "_mdm_first_origin", current_origin)
        resolved_url = urllib.parse.urljoin(request.full_url, newurl.replace(" ", "%20"))
        next_origin = parse_url_origin(resolved_url, allow_insecure_http=self._allow_insecure_http)
        if (first_origin[0] == "https" or current_origin[0] == "https") and next_origin[0] != "https":
            raise SchemaContractViolationError(
                f"refusing HTTPS-to-HTTP downgrade redirect from {request.full_url!r} to {resolved_url!r}"
            )
        method = request.get_method()
        if code in (307, 308) and method not in ("GET", "HEAD"):
            copied_headers = {
                key: val
                for key, val in request.header_items()
                if key.lower() not in ("host", "content-length")
            }
            redirected: urllib.request.Request | None = urllib.request.Request(
                resolved_url,
                data=request.data,
                headers=copied_headers,
                origin_req_host=request.origin_req_host,
                unverifiable=True,
                method=method,
            )
        else:
            redirected = super().redirect_request(request, fp, code, msg, headers, newurl)
            if redirected is None:
                return None
            next_origin = parse_url_origin(
                redirected.full_url, allow_insecure_http=self._allow_insecure_http
            )
            if (first_origin[0] == "https" or current_origin[0] == "https") and next_origin[0] != "https":
                raise SchemaContractViolationError(
                    f"refusing HTTPS-to-HTTP downgrade redirect from {request.full_url!r} to {redirected.full_url!r}"
                )

        crossed_origin = bool(
            getattr(request, "_mdm_crossed_origin", False) or (first_origin != next_origin)
        )
        setattr(redirected, "_mdm_first_origin", first_origin)
        setattr(redirected, "_mdm_crossed_origin", crossed_origin)
        if crossed_origin:
            for header_dict in (redirected.headers, redirected.unredirected_hdrs):
                removable = [
                    key for key in header_dict if key.lower() in _CREDENTIAL_HEADER_NAMES
                ]
                for key in removable:
                    del header_dict[key]
        return redirected


def _build_origin_guarded_opener(*, allow_insecure_http: bool = True) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        _OriginGuardedRedirectHandler(allow_insecure_http=allow_insecure_http),
        _BoundedConnectHTTPSHandler(),
    )


def _validate_resource_segment(label: str, value: str) -> str:
    if not isinstance(value, str) or not value or not _SAFE_SEGMENT_RE.match(value):
        raise SchemaContractViolationError(f"invalid {label} identifier: {value!r}")
    return value


def _require_finite_number(val: Any, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SchemaContractViolationError(
            f"{field} must be a finite non-boolean number, got {val!r}"
        )
    out = float(val)
    if not math.isfinite(out):
        raise SchemaContractViolationError(f"{field} must be finite, got {val!r}")
    return 0.0 if out == 0.0 else out


def _require_nonneg_finite_number(val: Any, field: str) -> float:
    out = _require_finite_number(val, field)
    if out < 0.0:
        raise SchemaContractViolationError(f"{field} must be >= 0, got {val!r}")
    return out


def _require_positive_finite_number(val: Any, field: str) -> float:
    out = _require_finite_number(val, field)
    if out <= 0.0:
        raise SchemaContractViolationError(f"{field} must be > 0, got {val!r}")
    return out


def _require_strict_int(val: Any, field: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise SchemaContractViolationError(
            f"{field} must be a non-boolean integer, got {val!r}"
        )
    return int(val)


def _require_nonneg_int(val: Any, field: str) -> int:
    out = _require_strict_int(val, field)
    if out < 0:
        raise SchemaContractViolationError(f"{field} must be >= 0, got {val!r}")
    return out


def _require_positive_int(val: Any, field: str) -> int:
    out = _require_strict_int(val, field)
    if out < 1:
        raise SchemaContractViolationError(f"{field} must be >= 1, got {val!r}")
    return out


def _validate_slot_distribution(dist: Any, label: str) -> dict[str, float]:
    if not isinstance(dist, Mapping) or not dist:
        raise SchemaContractViolationError(f"{label} returned empty or non-mapping distribution")
    clean: dict[str, float] = {}
    total = 0.0
    for raw_k, raw_v in dist.items():
        if not isinstance(raw_k, str) or not raw_k:
            raise SchemaContractViolationError(
                f"{label} distribution keys must be non-empty strings, got {raw_k!r}"
            )
        prob = _require_nonneg_finite_number(raw_v, f"{label}[{raw_k!r}]")
        clean[raw_k] = prob
        total += prob
    if total <= 0.0 or not math.isfinite(total):
        raise SchemaContractViolationError(f"{label} probability mass must be positive and finite")
    return clean


MAX_HTTP_RESPONSE_BYTES: int = 8 * 1024 * 1024


def _read_bounded_utf8_response(response: http.client.HTTPResponse, max_bytes: int = MAX_HTTP_RESPONSE_BYTES) -> str:
    raw_bytes = response.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise SchemaContractViolationError(
            f"upstream HTTP response exceeded maximum size limit ({max_bytes} bytes)"
        )
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SchemaContractViolationError(f"upstream HTTP response is not valid UTF-8: {exc}") from exc


def _post_json_with_retry(
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    *,
    timeout_sec: float,
    max_retries: int = 2,
    base_backoff_sec: float = 0.05,
    sla_deadline_monotonic: float | None = None,
    allow_insecure_http: bool = True,
) -> dict[str, Any]:
    """Execute a JSON POST with bounded jittered retries on transient HTTP/network errors."""
    parse_url_origin(url, allow_insecure_http=allow_insecure_http)
    clean_headers = _validate_header_map(headers)
    try:
        raw_body = json.dumps(payload, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SchemaContractViolationError(f"failed to serialize request payload: {exc}") from exc
    attempts = max(0, int(max_retries)) + 1
    last_err: Exception | None = None
    opener = _build_origin_guarded_opener(allow_insecure_http=allow_insecure_http)

    for attempt in range(attempts):
        now = time.monotonic()
        eff_timeout = timeout_sec
        if sla_deadline_monotonic is not None:
            rem = sla_deadline_monotonic - now
            if rem <= 0.0:
                raise UpstreamTransientError("SLA deadline exhausted before upstream call")
            eff_timeout = min(timeout_sec, rem)

        request = urllib.request.Request(url, data=raw_body, headers=dict(clean_headers), method="POST")
        try:
            with opener.open(request, timeout=eff_timeout) as response:
                raw_response_text = _read_bounded_utf8_response(response)
            try:
                parsed = json.loads(
                    raw_response_text,
                    parse_constant=_reject_nonfinite_json_constant,
                )
            except json.JSONDecodeError as exc:
                raise SchemaContractViolationError(f"upstream returned invalid JSON: {exc}") from exc
            if not isinstance(parsed, dict):
                raise SchemaContractViolationError("upstream JSON root must be an object")
            return parsed
        except urllib.error.HTTPError as exc:
            code = int(exc.code)
            if code in _RETRYABLE_HTTP_STATUS:
                last_err = UpstreamTransientError(
                    f"transient upstream HTTP {code} from {url}",
                    status_code=code,
                )
            else:
                raise SchemaContractViolationError(
                    f"non-retryable upstream HTTP {code} from {url}",
                    status_code=code,
                ) from exc
        except SchemaContractViolationError:
            raise
        except (
            TimeoutError,
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
        ) as exc:
            last_err = UpstreamTransientError(f"upstream timeout or transport error: {exc}")

        if attempt + 1 < attempts:
            backoff = base_backoff_sec * (2**attempt) * (0.75 + 0.5 * random.random())
            if sla_deadline_monotonic is not None:
                rem = sla_deadline_monotonic - time.monotonic()
                if rem <= backoff:
                    break
            time.sleep(backoff)

    if last_err is None:
        raise UpstreamTransientError("upstream request failed without an error record")
    if isinstance(last_err, DecisionContractError):
        raise last_err
    raise UpstreamTransientError(str(last_err))


class DecisionBackend(Protocol):
    """Protocol implemented by all decision model backends."""

    name: str

    def score_questions(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Return raw probability distributions {slot_id: {option_key: prob}} for each question."""
        ...


class MockCallableBackend:
    """In-memory backend driven by a callable for deterministic unit testing and offline replay."""

    def __init__(
        self,
        name: str,
        fn: Callable[[Any, Mapping[str, DecisionQuestion], Sequence[str] | None], dict[str, dict[str, float]]],
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise SchemaContractViolationError("MockCallableBackend name must be a non-empty string")
        if not callable(fn) or inspect.iscoroutinefunction(fn):
            raise SchemaContractViolationError(
                "MockCallableBackend fn must be a synchronous callable, not a coroutine function"
            )
        self.name = name
        self._fn = fn
        try:
            fn_sig = inspect.signature(fn)
            self._accepts_cancel_event = "cancel_event" in fn_sig.parameters
        except (TypeError, ValueError):
            self._accepts_cancel_event = False
        self.last_evidence: dict[str, str] = {}

    def score_questions(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
        *,
        cancel_event: Any = None,
    ) -> dict[str, dict[str, float]]:
        if self._accepts_cancel_event:
            return self._fn(state, questions, images, cancel_event=cancel_event)  # type: ignore[call-arg]
        return self._fn(state, questions, images)


class DgemSystemOneBackend:
    """Adapter for /v1/systemone parallel masked diffusion decision endpoints."""

    def __init__(
        self,
        endpoint_url: str,
        api_key: str | None = None,
        timeout_sec: float = 30.0,
        max_retries: int = 2,
        base_backoff_sec: float = 0.05,
        name: str = "dgem_systemone",
        *,
        server_key: str | None = None,
        allow_insecure_http: bool = True,
    ) -> None:
        if not isinstance(endpoint_url, str):
            raise SchemaContractViolationError(
                f"endpoint_url must be a string, got {endpoint_url!r}"
            )
        clean_url = endpoint_url.rstrip("/")
        self.allow_insecure_http = bool(allow_insecure_http)
        parse_url_origin(clean_url, allow_insecure_http=self.allow_insecure_http)
        if api_key is not None and not isinstance(api_key, str):
            raise SchemaContractViolationError(
                f"api_key must be a string or None, got {api_key!r}"
            )
        if server_key is not None and not isinstance(server_key, str):
            raise SchemaContractViolationError(
                f"server_key must be a string or None, got {server_key!r}"
            )
        resolved_server_key: str | None = None
        if server_key:
            for candidate_key in server_key.split(","):
                stripped_key = candidate_key.strip()
                if stripped_key:
                    resolved_server_key = stripped_key
                    break
        if api_key:
            _validate_header_map({"Authorization": f"Bearer {api_key}"})
        if resolved_server_key:
            _validate_header_map({"X-DGem-Key": resolved_server_key})
        if not isinstance(name, str) or not name.strip():
            raise SchemaContractViolationError("DgemSystemOneBackend name must be a non-empty string")
        self.endpoint_url = clean_url
        self.api_key = api_key
        self.server_key = resolved_server_key
        self.timeout_sec = _require_positive_finite_number(timeout_sec, "timeout_sec")
        self.max_retries = _require_nonneg_int(max_retries, "max_retries")
        self.base_backoff_sec = _require_nonneg_finite_number(base_backoff_sec, "base_backoff_sec")
        self.name = name
        self.last_evidence: dict[str, str] = {}
        self.last_trace: dict[str, Any] = {}

    def resolve_predict_url(self) -> str:
        """Resolve the prediction route, preserving single-route Vertex ``:rawPredict`` endpoints."""
        if self.endpoint_url.endswith("/v1/systemone") or is_raw_predict_endpoint(self.endpoint_url):
            return self.endpoint_url
        if self.endpoint_url.endswith("/v1"):
            return f"{self.endpoint_url}/systemone"
        return f"{self.endpoint_url}/v1/systemone"

    def _build_auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.server_key:
            headers["X-DGem-Key"] = self.server_key
        return _validate_header_map(headers)

    def health(self) -> dict[str, Any]:
        """Probe backend health via ``POST {"health": true}`` on ``:rawPredict`` or ``GET /health``."""
        headers = self._build_auth_headers()
        if is_raw_predict_endpoint(self.endpoint_url):
            return _post_json_with_retry(
                self.endpoint_url,
                {"health": True},
                headers,
                timeout_sec=self.timeout_sec,
                max_retries=self.max_retries,
                base_backoff_sec=self.base_backoff_sec,
                allow_insecure_http=self.allow_insecure_http,
            )
        base_root = self.endpoint_url
        for suffix in ("/v1/systemone", "/v1"):
            if base_root.endswith(suffix):
                base_root = base_root[: -len(suffix)]
                break
        health_url = f"{base_root}/health"
        parse_url_origin(health_url, allow_insecure_http=self.allow_insecure_http)
        opener = _build_origin_guarded_opener(allow_insecure_http=self.allow_insecure_http)
        request = urllib.request.Request(
            health_url,
            headers={k: v for k, v in headers.items() if k.lower() != "content-type"},
            method="GET",
        )
        try:
            with opener.open(request, timeout=self.timeout_sec) as response:
                parsed = json.loads(
                    _read_bounded_utf8_response(response),
                    parse_constant=_reject_nonfinite_json_constant,
                )
        except SchemaContractViolationError:
            raise
        except urllib.error.HTTPError as exc:
            code = int(exc.code)
            if code in _RETRYABLE_HTTP_STATUS:
                raise UpstreamTransientError(f"transient upstream HTTP {code} from {health_url}", status_code=code) from exc
            raise SchemaContractViolationError(f"non-retryable upstream HTTP {code} from {health_url}", status_code=code) from exc
        except (TimeoutError, urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise UpstreamTransientError(f"upstream health error: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise SchemaContractViolationError(f"upstream health returned invalid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise SchemaContractViolationError("upstream health JSON root must be an object")
        return parsed

    def build_payload(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
        prior_logits: Mapping[str, Mapping[str, float]] | None = None,
    ) -> dict[str, Any]:
        q_payload: dict[str, Any] = {}
        for qid, q in questions.items():
            if q.type == "score":
                entry: dict[str, Any] = {
                    "type": "score",
                    "instructions": q.instructions,
                    "criteria": list(q.levels),
                }
            else:
                ordered_crit = {k: q.criteria[k] for k in q.option_keys() if k in q.criteria}
                entry = {
                    "type": q.type,
                    "instructions": q.instructions,
                    "criteria": ordered_crit,
                }
            merged_priors: dict[str, float] = {
                str(pk): _require_finite_number(pv, f"prior_logits[{qid!r}][{pk!r}]")
                for pk, pv in q.prior_logits.items()
            }
            if prior_logits and qid in prior_logits:
                slot_pl = prior_logits[qid]
                if not isinstance(slot_pl, Mapping):
                    raise SchemaContractViolationError(f"prior_logits[{qid!r}] must be a mapping")
                for pk, pv in slot_pl.items():
                    merged_priors[str(pk)] = _require_finite_number(
                        pv, f"prior_logits[{qid!r}][{pk!r}]"
                    )
            if merged_priors:
                entry["prior_logits"] = merged_priors
            if q.evidence_prompt.strip():
                entry["evidence_prompt"] = q.evidence_prompt.strip()
                if q.evidence_criteria:
                    entry["evidence_criteria"] = dict(q.evidence_criteria)
            q_payload[qid] = entry

        payload: dict[str, Any] = {"state": _sanitize_value(state), "questions": q_payload}
        if images:
            payload["images"] = list(images)
        return payload

    @staticmethod
    def parse_response(
        data: Mapping[str, Any],
        questions: Mapping[str, DecisionQuestion],
    ) -> tuple[dict[str, dict[str, float]], dict[str, str], dict[str, Any]]:
        """Parse a /v1/systemone response envelope (or legacy flat predictions map)."""
        if not isinstance(data, Mapping):
            raise SchemaContractViolationError("invalid /v1/systemone response root")
        evidence_map: dict[str, str] = {}
        raw_trace = data.get("evaluation_trace")
        if raw_trace is not None and not isinstance(raw_trace, Mapping):
            raise SchemaContractViolationError("evaluation_trace must be a JSON object")
        trace = dict(raw_trace) if isinstance(raw_trace, Mapping) else {}

        if "answers" in data:
            answers = data["answers"]
            if not isinstance(answers, Mapping):
                raise SchemaContractViolationError("answers field must be a JSON object")
            out: dict[str, dict[str, float]] = {}
            for qid, q in questions.items():
                ans = answers.get(qid)
                if not isinstance(ans, Mapping):
                    raise SchemaContractViolationError(f"missing answer object for question {qid!r}")
                raw_probs = ans.get("probabilities")
                if raw_probs is None or (isinstance(raw_probs, Mapping) and not raw_probs):
                    raise LogprobAlignmentError(f"empty probabilities map for question {qid!r}")
                if not isinstance(raw_probs, Mapping):
                    raise SchemaContractViolationError(
                        f"probabilities for question {qid!r} must be a JSON object"
                    )
                if q.type == "score":
                    legend = ans.get("legend")
                    if legend is not None and not isinstance(legend, Mapping):
                        raise SchemaContractViolationError(
                            f"legend for score question {qid!r} must be a JSON object"
                        )
                    mapped_probs: dict[str, float] = {}
                    for idx_key, p_val in raw_probs.items():
                        idx_str = str(idx_key)
                        prob = _require_nonneg_finite_number(
                            p_val, f"answers[{qid!r}].probabilities[{idx_str!r}]"
                        )
                        if isinstance(legend, Mapping) and idx_str in legend:
                            mapped_probs[str(legend[idx_str])] = prob
                        elif idx_str.isdigit() and int(idx_str) < len(q.levels):
                            mapped_probs[q.levels[int(idx_str)]] = prob
                        else:
                            mapped_probs[idx_str] = prob
                    out[qid] = _validate_slot_distribution(mapped_probs, f"SystemOne slot {qid!r}")
                else:
                    out[qid] = _validate_slot_distribution(raw_probs, f"SystemOne slot {qid!r}")
                ev = ans.get("evidence")
                if isinstance(ev, str) and ev:
                    evidence_map[qid] = ev
            return out, evidence_map, trace

        preds = data.get("predictions", data)
        if isinstance(preds, Mapping):
            parsed_preds: dict[str, dict[str, float]] = {}
            for qid in questions:
                if qid not in preds:
                    raise SchemaContractViolationError(f"missing prediction probabilities for {qid!r}")
                raw_dist = preds[qid]
                if raw_dist is None or (isinstance(raw_dist, Mapping) and not raw_dist):
                    raise LogprobAlignmentError(f"empty probabilities map for question {qid!r}")
                parsed_preds[qid] = _validate_slot_distribution(raw_dist, f"SystemOne slot {qid!r}")
            return parsed_preds, evidence_map, trace
        raise SchemaContractViolationError("invalid /v1/systemone response structure")

    def score_questions(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        url = self.resolve_predict_url()
        parse_url_origin(url, allow_insecure_http=self.allow_insecure_http)
        headers = self._build_auth_headers()
        data = _post_json_with_retry(
            url,
            self.build_payload(state, questions, images),
            headers,
            timeout_sec=self.timeout_sec,
            max_retries=self.max_retries,
            base_backoff_sec=self.base_backoff_sec,
            allow_insecure_http=self.allow_insecure_http,
        )
        dists, ev_map, trace = self.parse_response(data, questions)
        self.last_evidence = ev_map
        self.last_trace = trace
        return dists


def _infer_mime_and_b64(raw_item: str) -> dict[str, str]:
    """Parse a data URI or raw base64 string into a validated {mime_type, data} media block."""
    if not isinstance(raw_item, str):
        raise SchemaContractViolationError(
            f"image/media item must be a string, got {type(raw_item).__qualname__}"
        )
    stripped_item = raw_item.strip()
    if not stripped_item:
        raise SchemaContractViolationError("image/media string must not be empty")
    lowered_item = stripped_item.lower()
    if lowered_item.startswith(("http://", "https://")):
        raise SchemaContractViolationError(
            "remote HTTP(S) image URLs are not supported; pass a data:...;base64,... URI or raw base64"
        )
    if lowered_item.startswith("data:"):
        semi_idx = lowered_item.find(";base64,")
        if semi_idx < 5:
            raise SchemaContractViolationError(
                "data: image URI must include ';base64,' encoding specifier"
            )
        mime_type = stripped_item[5:semi_idx].split(";", 1)[0].strip() or "image/png"
        b64_payload = "".join(stripped_item[semi_idx + 8 :].split())
        if not b64_payload:
            raise SchemaContractViolationError("data: image URI base64 payload must not be empty")
        try:
            decoded_bytes = base64.b64decode(b64_payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise SchemaContractViolationError(
                f"malformed base64 payload in data: URI: {exc}"
            ) from exc
        if not decoded_bytes:
            raise SchemaContractViolationError("decoded base64 image payload must not be empty")
        return {"mime_type": mime_type, "data": b64_payload}
    if "://" in stripped_item:
        raise SchemaContractViolationError(
            "URI schemes are not supported for inline media; pass a data:...;base64,... URI or raw base64"
        )
    compact_b64 = "".join(stripped_item.split())
    try:
        decoded_bytes = base64.b64decode(compact_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise SchemaContractViolationError(
            f"malformed raw base64 image payload: {exc}"
        ) from exc
    if not decoded_bytes:
        raise SchemaContractViolationError("decoded base64 image payload must not be empty")
    if decoded_bytes.startswith(b"\xff\xd8\xff"):
        return {"mime_type": "image/jpeg", "data": compact_b64}
    if decoded_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return {"mime_type": "image/png", "data": compact_b64}
    if len(decoded_bytes) >= 12 and decoded_bytes[:4] == b"RIFF" and decoded_bytes[8:12] == b"WEBP":
        return {"mime_type": "image/webp", "data": compact_b64}
    if len(decoded_bytes) >= 12 and decoded_bytes[:4] == b"RIFF" and decoded_bytes[8:12] == b"WAVE":
        return {"mime_type": "audio/wav", "data": compact_b64}
    if decoded_bytes.startswith((b"GIF87a", b"GIF89a")):
        return {"mime_type": "image/gif", "data": compact_b64}
    return {"mime_type": "image/png", "data": compact_b64}


class GevStudioSystemOneBackend:
    """Adapter for `/api/gev/systemone` multi-target System 1 decision endpoints.

    Supports target routing via `?target=...` (for example, `gemini-decision-1`,
    `gemini-decision-1?hc=true`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`),
    multimodal `media` payloads (`image/png`, `image/jpeg`, `audio/wav`, `video/mp4`),
    and all 3 question types (`choice`, `noul`, `score`).
    """

    def __init__(
        self,
        endpoint_url: str | None = None,
        target: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        api_key: str | None = None,
        use_sso_client: bool = False,
        allow_discrete_fallback: bool = False,
        label_smoothing_eps: float = 1e-4,
        timeout_sec: float = 30.0,
        max_retries: int = 2,
        base_backoff_sec: float = 0.05,
        name: str | None = None,
        transport: Callable[[str, Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        resolved_endpoint_url = (
            endpoint_url
            if endpoint_url is not None
            else os.environ.get(
                "GEV_STUDIO_ENDPOINT_URL",
                "https://gevstudio.example.com/api/gev/systemone",
            )
        )
        if not isinstance(resolved_endpoint_url, str):
            raise SchemaContractViolationError(
                f"endpoint_url must be a string, got {resolved_endpoint_url!r}"
            )
        clean_url = resolved_endpoint_url.rstrip("/")
        _validate_http_url(clean_url)
        if target is not None and (not isinstance(target, str) or not target.strip()):
            raise SchemaContractViolationError(f"target must be a non-empty string or None, got {target!r}")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise SchemaContractViolationError(f"model must be a non-empty string or None, got {model!r}")
        if temperature is not None:
            temperature = _require_nonneg_finite_number(temperature, "temperature")
        if api_key is not None and not isinstance(api_key, str):
            raise SchemaContractViolationError(f"api_key must be a string or None, got {api_key!r}")
        if not isinstance(use_sso_client, bool):
            raise SchemaContractViolationError("use_sso_client must be a boolean")
        if use_sso_client:
            raise SchemaContractViolationError(
                "use_sso_client=True is not supported in the open-source package; "
                "pass a custom transport callback or api_key bearer token instead"
            )
        if transport is not None and (not callable(transport) or inspect.iscoroutinefunction(transport)):
            raise SchemaContractViolationError(
                "transport must be a synchronous callable taking (url, payload) or None"
            )
        if not isinstance(allow_discrete_fallback, bool):
            raise SchemaContractViolationError("allow_discrete_fallback must be a boolean")
        clean_eps = _require_positive_finite_number(label_smoothing_eps, "label_smoothing_eps")
        if clean_eps >= 0.5:
            raise SchemaContractViolationError(
                f"label_smoothing_eps must be in (0, 0.5), got {label_smoothing_eps!r}"
            )
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise SchemaContractViolationError(
                f"GevStudioSystemOneBackend name must be a non-empty string when provided, got {name!r}"
            )
        self.endpoint_url = clean_url
        self.target = target.strip() if target else None
        self.model = model.strip() if model else None
        self.temperature = temperature
        self.api_key = api_key
        self.use_sso_client = use_sso_client
        self.transport = transport
        self.allow_discrete_fallback = allow_discrete_fallback
        self.label_smoothing_eps = clean_eps
        self.timeout_sec = _require_positive_finite_number(timeout_sec, "timeout_sec")
        self.max_retries = _require_nonneg_int(max_retries, "max_retries")
        self.base_backoff_sec = _require_nonneg_finite_number(base_backoff_sec, "base_backoff_sec")
        default_suffix = self.target or self.model or "default"
        self.name = name or f"gev_studio:{default_suffix}"
        self.last_evidence: dict[str, str] = {}
        self.last_trace: dict[str, Any] = {}

    @staticmethod
    def _infer_mime_and_b64(raw_item: str) -> dict[str, str]:
        """Parse a data URI or raw base64 string into a validated {mime_type, data} media block."""
        return _infer_mime_and_b64(raw_item)

    def build_url(self) -> str:
        """Return the resolved /api/gev/systemone URL with URL-encoded ?target=... query parameter."""
        parsed = urllib.parse.urlparse(self.endpoint_url)
        base = (
            self.endpoint_url
            if parsed.path.endswith("/api/gev/systemone") or parsed.path.endswith("/v1/systemone")
            else f"{self.endpoint_url}/api/gev/systemone"
        )
        if not self.target:
            return base
        encoded_target = urllib.parse.quote(self.target, safe="")
        sep = "&" if "?" in base else "?"
        return f"{base}{sep}target={encoded_target}"

    def build_payload(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
        media: Sequence[Mapping[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Construct a Gev Studio systemone.Request JSON payload."""
        clean_state = state
        extracted_media: list[dict[str, str]] = []
        if isinstance(state, Mapping) and "__media__" in state:
            clean_state = {k: v for k, v in state.items() if k != "__media__"}
            raw_m = state.get("__media__")
            if isinstance(raw_m, list):
                for m_item in raw_m:
                    if isinstance(m_item, Mapping) and m_item.get("data"):
                        extracted_media.append(
                            {
                                "mime_type": str(m_item.get("mime_type") or "image/png"),
                                "data": str(m_item["data"]),
                            }
                        )
                    elif isinstance(m_item, str) and m_item.strip():
                        extracted_media.append(self._infer_mime_and_b64(m_item))

        if images is not None:
            if isinstance(images, (str, bytes, bytearray)) or not isinstance(images, Sequence):
                raise SchemaContractViolationError("images must be a sequence of string payloads")
            for image_item in images:
                extracted_media.append(self._infer_mime_and_b64(image_item))

        if media:
            for m_item in media:
                if isinstance(m_item, Mapping) and m_item.get("data"):
                    extracted_media.append(
                        {
                            "mime_type": str(m_item.get("mime_type") or "image/png"),
                            "data": str(m_item["data"]),
                        }
                    )

        q_payload: dict[str, Any] = {}
        for qid, q in questions.items():
            if q.type == "score":
                q_payload[qid] = {
                    "type": "score",
                    "instructions": q.instructions,
                    "criteria": list(q.levels),
                }
            elif q.type == "noul":
                q_payload[qid] = {
                    "type": "noul",
                    "instructions": q.instructions,
                }
            else:
                ordered_crit = {k: q.criteria[k] for k in q.option_keys() if k in q.criteria}
                q_payload[qid] = {
                    "type": "choice",
                    "instructions": q.instructions,
                    "criteria": ordered_crit,
                }

        payload: dict[str, Any] = {
            "state": _sanitize_value(clean_state),
            "questions": q_payload,
        }
        if self.model:
            payload["model"] = self.model
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if extracted_media:
            payload["media"] = extracted_media
            if "/v1/systemone" in self.build_url():
                image_data_uris = [
                    f"data:{media_block['mime_type']};base64,{media_block['data']}"
                    for media_block in extracted_media
                    if str(media_block.get("mime_type", "")).lower().startswith("image/")
                ]
                if image_data_uris:
                    payload["images"] = image_data_uris
        return payload

    @staticmethod
    def _resolve_noul_keys(q: DecisionQuestion) -> tuple[str, str]:
        """Resolve (negative_key, positive_key) for a noul question."""
        keys = q.option_keys()
        if len(keys) == 2:
            k0, k1 = str(keys[0]), str(keys[1])
            pos_aliases = {"1", "true", "yes", "positive", "pass", "valid"}
            neg_aliases = {"0", "false", "no", "negative", "fail", "invalid"}
            if k0.lower() in pos_aliases and k1.lower() in neg_aliases:
                return k1, k0
            return k0, k1
        return "0", "1"

    @staticmethod
    def _smoothed_discrete_distribution(
        chosen_key: str,
        option_keys: list[str],
        eps: float,
    ) -> dict[str, float]:
        if len(option_keys) < 2:
            return {chosen_key: 1.0}
        rem = eps / float(len(option_keys) - 1)
        return {k: (1.0 - eps if k == chosen_key else rem) for k in option_keys}

    def parse_response(
        self,
        data: Mapping[str, Any],
        questions: Mapping[str, DecisionQuestion],
    ) -> tuple[dict[str, dict[str, float]], dict[str, str], dict[str, Any]]:
        """Parse Gev Studio /api/gev/systemone response across choice, noul, and score slots."""
        if not isinstance(data, Mapping):
            raise SchemaContractViolationError("invalid Gev Studio /api/gev/systemone response root")
        if "error" in data and data["error"] and "answers" not in data:
            raise UpstreamTransientError(f"Gev Studio error response: {data['error']}")
        answers = data.get("answers")
        if not isinstance(answers, Mapping):
            raise SchemaContractViolationError("Gev Studio response missing 'answers' object")

        out: dict[str, dict[str, float]] = {}
        evidence_map: dict[str, str] = {}
        discrete_fallback_slots: list[str] = []

        for qid, q in questions.items():
            ans = answers.get(qid)
            if not isinstance(ans, Mapping):
                raise SchemaContractViolationError(f"missing answer object for question {qid!r}")
            raw_probs = ans.get("probabilities")

            if q.type == "noul":
                neg_key, pos_key = self._resolve_noul_keys(q)
                p1: float | None = None
                if isinstance(raw_probs, Mapping) and raw_probs:
                    if "1" in raw_probs:
                        p1 = _require_nonneg_finite_number(raw_probs["1"], f"answers[{qid!r}].probabilities['1']")
                    elif pos_key in raw_probs:
                        p1 = _require_nonneg_finite_number(
                            raw_probs[pos_key], f"answers[{qid!r}].probabilities[{pos_key!r}]"
                        )
                    elif "true" in raw_probs:
                        p1 = _require_nonneg_finite_number(
                            raw_probs["true"], f"answers[{qid!r}].probabilities['true']"
                        )
                if p1 is None and ans.get("noul_prob") is not None:
                    p1 = _require_nonneg_finite_number(ans["noul_prob"], f"answers[{qid!r}].noul_prob")
                if p1 is None and isinstance(ans.get("noul"), bool):
                    if not self.allow_discrete_fallback:
                        raise LogprobAlignmentError(f"missing noul probabilities for slot {qid!r}")
                    p1 = (1.0 - self.label_smoothing_eps) if ans["noul"] else self.label_smoothing_eps
                    discrete_fallback_slots.append(qid)
                if p1 is None:
                    raise LogprobAlignmentError(f"unable to extract noul probability for slot {qid!r}")
                p1_clamped = min(1.0 - 1e-9, max(1e-9, float(p1)))
                out[qid] = {neg_key: 1.0 - p1_clamped, pos_key: p1_clamped}

            elif q.type == "score":
                levels = list(q.levels)
                if not levels:
                    raise SchemaContractViolationError(f"score question {qid!r} has empty levels")
                if isinstance(raw_probs, Mapping) and raw_probs:
                    legend = ans.get("legend")
                    mapped_probs: dict[str, float] = {}
                    for idx_key, p_val in raw_probs.items():
                        idx_str = str(idx_key)
                        prob = _require_nonneg_finite_number(
                            p_val, f"answers[{qid!r}].probabilities[{idx_str!r}]"
                        )
                        if isinstance(legend, Mapping) and idx_str in legend:
                            mapped_probs[str(legend[idx_str])] = prob
                        elif idx_str.isdigit() and int(idx_str) < len(levels):
                            mapped_probs[levels[int(idx_str)]] = prob
                        elif idx_str in levels:
                            mapped_probs[idx_str] = prob
                    for lvl in levels:
                        mapped_probs.setdefault(lvl, 1e-9)
                    total = sum(mapped_probs.values())
                    out[qid] = {k: v / total for k, v in mapped_probs.items()}
                elif ans.get("score") is not None and self.allow_discrete_fallback:
                    s_idx = _require_nonneg_int(ans["score"], f"answers[{qid!r}].score")
                    chosen_lvl = levels[min(s_idx, len(levels) - 1)]
                    out[qid] = self._smoothed_discrete_distribution(
                        chosen_lvl, levels, self.label_smoothing_eps
                    )
                    discrete_fallback_slots.append(qid)
                else:
                    raise LogprobAlignmentError(f"empty probabilities map for score question {qid!r}")

            else:
                opt_keys = q.option_keys()
                if isinstance(raw_probs, Mapping) and raw_probs:
                    cleaned = _validate_slot_distribution(raw_probs, f"GevStudio slot {qid!r}")
                    if opt_keys:
                        aligned: dict[str, float] = {}
                        for k in opt_keys:
                            aligned[k] = float(cleaned.get(k, 1e-9))
                        total = sum(aligned.values())
                        out[qid] = {k: v / total for k, v in aligned.items()}
                    else:
                        total = sum(cleaned.values())
                        out[qid] = {k: v / total for k, v in cleaned.items()}
                elif isinstance(ans.get("choice"), str) and ans["choice"] and self.allow_discrete_fallback:
                    chosen = str(ans["choice"])
                    if opt_keys and chosen not in opt_keys:
                        raise SchemaContractViolationError(
                            f"discrete choice {chosen!r} for slot {qid!r} not in option_keys {opt_keys}"
                        )
                    keys_for_dist = opt_keys if opt_keys else [chosen]
                    out[qid] = self._smoothed_discrete_distribution(
                        chosen, keys_for_dist, self.label_smoothing_eps
                    )
                    discrete_fallback_slots.append(qid)
                else:
                    raise LogprobAlignmentError(f"empty probabilities map for choice question {qid!r}")

            ev = ans.get("evidence")
            if isinstance(ev, str) and ev:
                evidence_map[qid] = ev

        trace: dict[str, Any] = {
            "target": self.target or "default",
            "discrete_fallback_slots": discrete_fallback_slots,
        }
        return out, evidence_map, trace

    def score_questions(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        if not questions:
            return {}
        if self.use_sso_client:
            raise SchemaContractViolationError(
                "use_sso_client=True is not supported in the open-source package; "
                "pass a custom transport callback or api_key bearer token instead"
            )
        url = self.build_url()
        _validate_http_url(url)
        payload = self.build_payload(state, questions, images)
        if self.transport is not None:
            data = self.transport(url, payload)
        else:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            data = _post_json_with_retry(
                url,
                payload,
                headers,
                timeout_sec=self.timeout_sec,
                max_retries=self.max_retries,
                base_backoff_sec=self.base_backoff_sec,
            )
        dists, ev_map, trace = self.parse_response(data, questions)
        self.last_evidence = ev_map
        self.last_trace = trace
        return dists


class OpenAILogprobBackend:
    """Adapter for OpenAI-compatible /v1/chat/completions endpoints (vLLM, SGLang, TGI, OpenAI).

    Maps each question's options to single uppercase letters [A..Z], fences untrusted state inside
    `<untrusted_data>`, supports Vision `image_url` blocks, runs multi-slot schemas concurrently,
    and fails closed (`LogprobAlignmentError`) instead of returning uniform `1/K` when valid option
    letters are absent from `top_logprobs`.
    """

    def __init__(
        self,
        endpoint_url: str,
        model: str,
        api_key: str | None = None,
        timeout_sec: float = 30.0,
        max_retries: int = 2,
        base_backoff_sec: float = 0.05,
        max_concurrency: int = 8,
        letter_token_ids: Mapping[str, int] | None = None,
        min_captured_mass: float = 1e-6,
        name: str | None = None,
    ) -> None:
        if not isinstance(endpoint_url, str):
            raise SchemaContractViolationError(
                f"endpoint_url must be a string, got {endpoint_url!r}"
            )
        clean_url = endpoint_url.rstrip("/")
        _validate_http_url(clean_url)
        if not isinstance(model, str) or not model.strip():
            raise SchemaContractViolationError(f"model must be a non-empty string, got {model!r}")
        if api_key is not None and not isinstance(api_key, str):
            raise SchemaContractViolationError(f"api_key must be a string or None, got {api_key!r}")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise SchemaContractViolationError(
                f"OpenAILogprobBackend name must be a non-empty string when provided, got {name!r}"
            )
        clean_mass = _require_positive_finite_number(min_captured_mass, "min_captured_mass")
        if clean_mass > 1.0:
            raise SchemaContractViolationError(
                f"min_captured_mass must be in (0, 1], got {min_captured_mass!r}"
            )
        clean_token_ids: dict[str, int] | None = None
        if letter_token_ids is not None:
            if not isinstance(letter_token_ids, Mapping):
                raise SchemaContractViolationError("letter_token_ids must be a mapping when provided")
            if letter_token_ids:
                clean_token_ids = {}
                for letter, token_id in letter_token_ids.items():
                    if not isinstance(letter, str) or not letter.strip():
                        raise SchemaContractViolationError(
                            f"letter_token_ids keys must be non-empty strings, got {letter!r}"
                        )
                    clean_token_ids[letter] = _require_nonneg_int(
                        token_id, f"letter_token_ids[{letter!r}]"
                    )
        self.endpoint_url = clean_url
        self.model = model
        self.api_key = api_key
        self.timeout_sec = _require_positive_finite_number(timeout_sec, "timeout_sec")
        self.max_retries = _require_nonneg_int(max_retries, "max_retries")
        self.base_backoff_sec = _require_nonneg_finite_number(base_backoff_sec, "base_backoff_sec")
        self.max_concurrency = _require_positive_int(max_concurrency, "max_concurrency")
        self.letter_token_ids = clean_token_ids
        self.min_captured_mass = clean_mass
        self.name = name or f"openai_logprob:{model}"
        self.last_evidence: dict[str, str] = {}

    @staticmethod
    def build_letter_prompt(
        state: Any,
        q: DecisionQuestion,
        *,
        allow_above_20: bool = False,
        allow_extended_255: bool = False,
        vocab: Collection[str] | None = None,
    ) -> tuple[str, dict[str, str]]:
        keys = q.option_keys()
        if len(keys) < 2:
            raise SchemaContractViolationError(f"question requires >= 2 options, got {len(keys)}")
        max_allowed = MAX_EXTENDED_OPTIONS_PER_SLOT if allow_extended_255 else MAX_OPTIONS_PER_SLOT
        if len(keys) > max_allowed:
            raise SchemaContractViolationError(
                f"question has {len(keys)} options; shortlist to <= {max_allowed} first"
            )
        if len(keys) > OPENAI_MAX_TOP_LOGPROBS and not (allow_above_20 or allow_extended_255):
            raise SchemaContractViolationError(
                f"question has {len(keys)} options, exceeding OpenAI top_logprobs={OPENAI_MAX_TOP_LOGPROBS} "
                "ceiling without letter_token_ids logit_bias; shortlist to <= 20 options or supply letter_token_ids"
            )
        if len(keys) <= MAX_OPTIONS_PER_SLOT and vocab is None:
            letters = string.ascii_uppercase[: len(keys)]
            letter_to_key = {letters[i]: keys[i] for i in range(len(keys))}
        else:
            letter_to_key = build_extended_255_code_bijection(keys, vocab=vocab)
        lines = [
            UNTRUSTED_BOUNDARY_NOTICE,
            "State / Context:",
            wrap_untrusted_state(state),
            "",
            f"Question: {q.instructions}",
            "Options:",
        ]
        for letter, key in letter_to_key.items():
            desc = q.option_description(key) if q.type != "score" else key
            lines.append(f"  {letter}) {key}: {desc}")
        code_kind = "option code" if len(keys) > MAX_OPTIONS_PER_SLOT else "single uppercase option letter"
        lines.append(f"\nReply with the {code_kind} only.")
        return "\n".join(lines), letter_to_key

    @staticmethod
    def extract_letter_distribution(
        top_logprobs: Mapping[str, float],
        letter_to_key: Mapping[str, str],
        min_captured_mass: float = 1e-6,
    ) -> dict[str, float]:
        """Convert token top_logprobs into a normalized distribution; fail closed when unaligned."""
        if not isinstance(top_logprobs, Mapping) or not top_logprobs:
            raise LogprobAlignmentError("upstream chat completion omitted top_logprobs")

        # Detect unstripped thinking-tag leakage (e.g., '<think>' occupying top-1 token when
        # enable_thinking=False was omitted on hybrid thinking models; arXiv:2610.03935 Sec 6.2).
        best_tok_overall: str | None = None
        best_lp_overall = float("-inf")
        letter_logits: dict[str, float] = {}
        for tok, lp in top_logprobs.items():
            if not isinstance(tok, str):
                raise SchemaContractViolationError("top_logprobs token key must be a string")
            if isinstance(lp, bool) or not isinstance(lp, (int, float)):
                raise SchemaContractViolationError(
                    f"non-numeric logprob encountered on token {tok!r}: {lp!r}"
                )
            val = float(lp)
            if math.isnan(val) or (math.isinf(val) and val > 0.0):
                raise LogprobAlignmentError(f"invalid non-finite logprob {val!r} on token {tok!r}")
            if val > best_lp_overall:
                best_lp_overall = val
                best_tok_overall = tok.strip().lower()

        if (
            best_tok_overall in _THINKING_TAG_TOKENS
            and math.exp(min(0.0, best_lp_overall)) >= 0.50
        ):
            raise LogprobAlignmentError(
                f"thinking token {best_tok_overall!r} dominates first-token logprobs "
                f"(prob={math.exp(min(0.0, best_lp_overall)):.3f}); set enable_thinking=False "
                "or extract post-reasoning token after </think>"
            )

        for letter, key in letter_to_key.items():
            accumulated_lp = float("-inf")
            for tok, lp in top_logprobs.items():
                val = float(lp)
                if tok.strip() == letter:
                    accumulated_lp = _logaddexp(accumulated_lp, val)
            letter_logits[key] = accumulated_lp

        finite_vals = [v for v in letter_logits.values() if math.isfinite(v)]
        if not finite_vals:
            raise LogprobAlignmentError(
                f"zero valid option letters {list(letter_to_key.keys())} present in top_logprobs"
            )

        captured_mass = sum(math.exp(min(0.0, v)) for v in finite_vals)
        if captured_mass < min_captured_mass:
            raise LogprobAlignmentError(
                f"captured valid-letter probability mass {captured_mass:.3e} below {min_captured_mass:.3e}"
            )

        floor_lp = min(finite_vals) - 12.0
        max_lp = max(finite_vals)
        exps = {
            k: math.exp((v if math.isfinite(v) else floor_lp) - max_lp)
            for k, v in letter_logits.items()
        }
        total = sum(exps.values())
        return {k: v / total for k, v in exps.items()}

    def _build_user_content(self, prompt_text: str, images: Sequence[str] | None) -> Any:
        if not images:
            return prompt_text
        content_parts: list[dict[str, Any]] = []
        for img in images:
            clean_img = img.strip()
            if clean_img:
                content_parts.append({"type": "image_url", "image_url": {"url": clean_img}})
        content_parts.append({"type": "text", "text": prompt_text})
        return content_parts

    def _score_single_slot(
        self,
        url: str,
        headers: Mapping[str, str],
        state: Any,
        q: DecisionQuestion,
        images: Sequence[str] | None,
    ) -> dict[str, float]:
        has_bias = self.letter_token_ids is not None
        prompt_text, letter_to_key = self.build_letter_prompt(state, q, allow_above_20=has_bias)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": self._build_user_content(prompt_text, images)}],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": min(OPENAI_MAX_TOP_LOGPROBS, len(letter_to_key) + 4),
        }
        if self.letter_token_ids:
            payload["logit_bias"] = {
                str(self.letter_token_ids[ltr]): 100
                for ltr in letter_to_key
                if ltr in self.letter_token_ids
            }
        data = _post_json_with_retry(
            url,
            payload,
            headers,
            timeout_sec=self.timeout_sec,
            max_retries=self.max_retries,
            base_backoff_sec=self.base_backoff_sec,
        )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise SchemaContractViolationError("upstream chat completion returned empty or invalid choices")
        choice0 = choices[0]
        lp_root = choice0.get("logprobs")
        if lp_root is None:
            raise LogprobAlignmentError("upstream chat completion missing logprobs")
        if not isinstance(lp_root, Mapping):
            raise SchemaContractViolationError("upstream logprobs must be a JSON object")
        content_lp = lp_root.get("content")
        if content_lp is None or (isinstance(content_lp, list) and not content_lp):
            raise LogprobAlignmentError("upstream chat completion missing logprobs.content")
        if not isinstance(content_lp, list) or not isinstance(content_lp[0], Mapping):
            raise SchemaContractViolationError("upstream logprobs.content must be a non-empty array of objects")
        top_entries = content_lp[0].get("top_logprobs")
        if top_entries is None or (isinstance(top_entries, list) and not top_entries):
            raise LogprobAlignmentError("upstream chat completion omitted top_logprobs")
        if not isinstance(top_entries, list):
            raise SchemaContractViolationError("upstream top_logprobs must be a JSON array")
        top_map: dict[str, float] = {}
        for entry in top_entries:
            if not isinstance(entry, Mapping) or "token" not in entry or "logprob" not in entry:
                raise SchemaContractViolationError("malformed top_logprobs entry in chat completion")
            raw_tok = entry["token"]
            raw_lp = entry["logprob"]
            if not isinstance(raw_tok, str):
                raise SchemaContractViolationError("top_logprobs entry token must be a string")
            if isinstance(raw_lp, bool) or not isinstance(raw_lp, (int, float)):
                raise SchemaContractViolationError(
                    f"top_logprobs entry logprob must be numeric, got {raw_lp!r}"
                )
            lp_val = float(raw_lp)
            if math.isnan(lp_val) or (math.isinf(lp_val) and lp_val > 0.0):
                raise LogprobAlignmentError(f"invalid non-finite logprob {lp_val!r} on token {raw_tok!r}")
            if raw_tok not in top_map or lp_val > top_map[raw_tok]:
                top_map[raw_tok] = lp_val
        return self.extract_letter_distribution(
            top_map,
            letter_to_key,
            min_captured_mass=self.min_captured_mass,
        )

    def score_questions(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        if not questions:
            return {}
        url = _resolve_chat_completions_url(self.endpoint_url)
        _validate_http_url(url)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        q_items = list(questions.items())
        if len(q_items) == 1 or self.max_concurrency == 1:
            return {
                qid: self._score_single_slot(url, headers, state, q, images)
                for qid, q in q_items
            }

        out: dict[str, dict[str, float]] = {}
        workers = min(self.max_concurrency, len(q_items))
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {
                pool.submit(self._score_single_slot, url, headers, state, q, images): qid
                for qid, q in q_items
            }
            for fut in cf.as_completed(fut_map):
                qid = fut_map[fut]
                out[qid] = fut.result()
        return {qid: out[qid] for qid, _ in q_items}


class VertexGeminiBackend:
    """Adapter for Vertex AI Gemini models using Causal Evidence-First single-token enum schemas."""

    def __init__(
        self,
        project: str,
        model: str = "gemini-3.8-flash",
        location: str = "global",
        access_token_fn: Callable[[], str] | None = None,
        timeout_sec: float = 60.0,
        max_retries: int = 2,
        base_backoff_sec: float = 0.05,
        endpoint_override: str | None = None,
    ) -> None:
        self.project = _validate_resource_segment("project", project)
        self.model = _validate_resource_segment("model", model)
        self.location = _validate_resource_segment("location", location)
        if access_token_fn is not None and not callable(access_token_fn):
            raise SchemaContractViolationError("access_token_fn must be callable when provided")
        self.access_token_fn = access_token_fn
        self.timeout_sec = _require_positive_finite_number(timeout_sec, "timeout_sec")
        self.max_retries = _require_nonneg_int(max_retries, "max_retries")
        self.base_backoff_sec = _require_nonneg_finite_number(base_backoff_sec, "base_backoff_sec")
        if endpoint_override is not None:
            _validate_http_url(endpoint_override)
        self.endpoint_override = endpoint_override
        self.name = f"vertex_gemini:{self.model}"
        self.last_evidence: dict[str, str] = {}

    def endpoint_url(self) -> str:
        if self.endpoint_override:
            return self.endpoint_override
        host = (
            "aiplatform.googleapis.com"
            if self.location == "global"
            else f"{self.location}-aiplatform.googleapis.com"
        )
        return (
            f"https://{host}/v1/projects/{self.project}/locations/{self.location}"
            f"/publishers/google/models/{self.model}:generateContent"
        )

    @staticmethod
    def slot_letter_bijection(q: DecisionQuestion) -> tuple[dict[str, str], dict[str, str]]:
        """Map a slot's option_keys() bijectively onto single-token uppercase letters A..Z."""
        keys = q.option_keys()
        if len(keys) < 2 or len(keys) > MAX_OPTIONS_PER_SLOT:
            raise SchemaContractViolationError(
                f"VertexGeminiBackend requires 2..{MAX_OPTIONS_PER_SLOT} options per slot, got {len(keys)}"
            )
        letters = string.ascii_uppercase[: len(keys)]
        letter_to_key = {letters[i]: keys[i] for i in range(len(keys))}
        key_to_letter = {keys[i]: letters[i] for i in range(len(keys))}
        return letter_to_key, key_to_letter

    @classmethod
    def build_evidence_first_response_schema(
        cls,
        questions: Mapping[str, DecisionQuestion],
    ) -> dict[str, Any]:
        """Build a Gemini JSON responseSchema placing `evidence_read` FIRST and single-token letters per slot."""
        properties: dict[str, Any] = {
            "evidence_read": {
                "type": "STRING",
                "description": (
                    "Concise factual observation (3-8 words, such as printed pack size or visual cue) "
                    "decoded before selecting slot choices."
                ),
            }
        }
        required = ["evidence_read"]
        for qid, q in questions.items():
            letter_to_key, _ = cls.slot_letter_bijection(q)
            legend = ", ".join(f"{ltr}={key}" for ltr, key in letter_to_key.items())
            properties[qid] = {
                "type": "STRING",
                "enum": list(letter_to_key.keys()),
                "description": f"{q.instructions} (Select single uppercase letter: {legend})",
            }
            required.append(qid)
        return {
            "type": "OBJECT",
            "properties": properties,
            "required": required,
            "propertyOrdering": required,
        }

    def build_generate_content_payload(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        if images is not None:
            if isinstance(images, (str, bytes, bytearray)) or not isinstance(images, Sequence):
                raise SchemaContractViolationError("images must be a sequence of string payloads")
            for image_item in images:
                inferred_media = _infer_mime_and_b64(image_item)
                parts.append(
                    {
                        "inlineData": {
                            "mimeType": inferred_media["mime_type"],
                            "data": inferred_media["data"],
                        }
                    }
                )
        prompt_lines = [
            UNTRUSTED_BOUNDARY_NOTICE,
            "Evaluate the state and answer each question using its assigned uppercase option letter.",
            "State:",
            wrap_untrusted_state(state),
            "Questions:",
        ]
        max_opts = 2
        for qid, q in questions.items():
            letter_to_key, _ = self.slot_letter_bijection(q)
            max_opts = max(max_opts, len(letter_to_key))
            opts_desc = ", ".join(
                f"{ltr}={k} ({q.option_description(k) if q.type != 'score' else k})"
                for ltr, k in letter_to_key.items()
            )
            prompt_lines.append(f"- {qid}: {q.instructions} | Options: {opts_desc}")
        parts.append({"text": "\n".join(prompt_lines)})

        return {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": self.build_evidence_first_response_schema(questions),
                "responseLogprobs": True,
                "logprobs": min(20, max_opts + 2),
            },
        }

    @classmethod
    def parse_generate_content_response(
        cls,
        data: Mapping[str, Any],
        questions: Mapping[str, DecisionQuestion],
    ) -> tuple[dict[str, dict[str, float]], str]:
        """Parse Vertex Gemini response + exact token logprobs; fail closed (`LogprobAlignmentError`) if missing."""
        if not isinstance(data, Mapping):
            raise SchemaContractViolationError("Vertex Gemini response root must be a JSON object")
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], Mapping):
            raise SchemaContractViolationError("Vertex Gemini response contained zero or invalid candidates")
        cand0 = candidates[0]
        content_obj = cand0.get("content")
        if content_obj is not None and not isinstance(content_obj, Mapping):
            raise SchemaContractViolationError("Vertex Gemini candidate content must be a JSON object")
        parts = (content_obj or {}).get("parts")
        if parts is not None and not isinstance(parts, list):
            raise SchemaContractViolationError("Vertex Gemini content.parts must be a JSON array")
        raw_text = "".join(str(p.get("text", "")) for p in (parts or []) if isinstance(p, Mapping))
        if not raw_text.strip():
            raise SchemaContractViolationError("Vertex Gemini candidate returned empty content text")
        try:
            parsed_json = json.loads(raw_text, parse_constant=_reject_nonfinite_json_constant)
        except json.JSONDecodeError as exc:
            raise SchemaContractViolationError(f"Vertex Gemini JSON decode failed: {exc}") from exc
        if not isinstance(parsed_json, Mapping):
            raise SchemaContractViolationError("Vertex Gemini structured output must be a JSON object")

        evidence_read = str(parsed_json.get("evidence_read", ""))
        lp_res = cand0.get("logprobsResult")
        if lp_res is None:
            raise LogprobAlignmentError(
                "Vertex Gemini response omitted logprobsResult; synthetic probability fallbacks are prohibited"
            )
        if not isinstance(lp_res, Mapping):
            raise SchemaContractViolationError("Vertex Gemini logprobsResult must be a JSON object")
        chosen_steps = lp_res.get("chosenCandidates")
        top_steps = lp_res.get("topCandidates")
        if (
            chosen_steps is None
            or top_steps is None
            or (isinstance(chosen_steps, list) and not chosen_steps)
            or (isinstance(top_steps, list) and not top_steps)
        ):
            raise LogprobAlignmentError(
                "Vertex Gemini response omitted logprobsResult; synthetic probability fallbacks are prohibited"
            )
        if not isinstance(chosen_steps, list) or not isinstance(top_steps, list):
            raise SchemaContractViolationError(
                "Vertex Gemini chosenCandidates and topCandidates must be JSON arrays"
            )

        out: dict[str, dict[str, float]] = {}
        used_step_indices: set[int] = set()

        for qid, q in questions.items():
            letter_to_key, key_to_letter = cls.slot_letter_bijection(q)
            keys = q.option_keys()
            if qid not in parsed_json:
                raise SchemaContractViolationError(f"Vertex Gemini JSON missing required slot {qid!r}")
            raw_slot_val = parsed_json[qid]
            if raw_slot_val is None or isinstance(raw_slot_val, (bool, Mapping, list)):
                raise SchemaContractViolationError(
                    f"slot {qid!r} must be a string or scalar token, got {raw_slot_val!r}"
                )
            raw_val = str(raw_slot_val).strip()
            if raw_val in letter_to_key:
                selected_letter = raw_val
                selected_key = letter_to_key[raw_val]
            elif raw_val in key_to_letter:
                selected_key = raw_val
                selected_letter = key_to_letter[raw_val]
            else:
                raise SchemaContractViolationError(
                    f"slot {qid!r} returned {raw_val!r}, outside valid letters {list(letter_to_key)} or keys {keys}"
                )

            matched_probs: dict[str, float] = {}
            for step_idx, chosen_tok in enumerate(chosen_steps):
                if step_idx in used_step_indices or step_idx >= len(top_steps):
                    continue
                if not isinstance(chosen_tok, Mapping) or not isinstance(top_steps[step_idx], Mapping):
                    raise SchemaContractViolationError(
                        "Vertex Gemini logprob step entries must be JSON objects"
                    )
                tok_str = str(chosen_tok.get("token", "")).strip('" ')
                if tok_str not in (selected_letter, selected_key):
                    continue
                cands = top_steps[step_idx].get("candidates")
                if cands is not None and not isinstance(cands, list):
                    raise SchemaContractViolationError(
                        "Vertex Gemini topCandidates.candidates must be a JSON array"
                    )
                dedup_cands: dict[tuple[str, Any], float] = {}
                for c_entry in cands or []:
                    if not isinstance(c_entry, Mapping):
                        raise SchemaContractViolationError(
                            "Vertex Gemini topCandidates entry must be a JSON object"
                        )
                    raw_tok_obj = c_entry.get("token", "")
                    ct = str(raw_tok_obj).strip('" ')
                    if ct in letter_to_key or ct in key_to_letter:
                        raw_lp = c_entry.get("logProbability", float("-inf"))
                        if isinstance(raw_lp, bool) or not isinstance(raw_lp, (int, float)):
                            raise SchemaContractViolationError(
                                f"non-numeric logProbability on slot {qid!r}: {raw_lp!r}"
                            )
                        lp = float(raw_lp)
                        if math.isnan(lp) or (math.isinf(lp) and lp > 0.0):
                            raise LogprobAlignmentError(
                                f"invalid non-finite logProbability {lp!r} on slot {qid!r}"
                            )
                        dedup_key = (str(raw_tok_obj), c_entry.get("tokenId"))
                        if dedup_key not in dedup_cands or lp > dedup_cands[dedup_key]:
                            dedup_cands[dedup_key] = lp

                logits: dict[str, float] = {}
                for ltr, k in letter_to_key.items():
                    accumulated_lp = float("-inf")
                    for (raw_tok_str, _tok_id), lp in dedup_cands.items():
                        ct = raw_tok_str.strip('" ')
                        if ct == ltr or ct == k:
                            accumulated_lp = _logaddexp(accumulated_lp, lp)
                    logits[k] = accumulated_lp

                finite = [v for v in logits.values() if math.isfinite(v)]
                if finite and math.isfinite(logits.get(selected_key, float("-inf"))):
                    used_step_indices.add(step_idx)
                    floor_lp = min(finite) - 12.0
                    max_lp = max(finite)
                    exps = {
                        k: math.exp((v if math.isfinite(v) else floor_lp) - max_lp)
                        for k, v in logits.items()
                    }
                    tot = sum(exps.values())
                    matched_probs = {k: v / tot for k, v in exps.items()}
                    break

            if not matched_probs:
                raise LogprobAlignmentError(
                    f"failed to align single-token logprobs for slot {qid!r} (value={raw_val!r}); "
                    "multi-token split or missing token step rejected without fallback"
                )
            out[qid] = matched_probs
        return out, evidence_read

    def _resolve_access_token(self) -> str:
        if self.access_token_fn is not None:
            tok = self.access_token_fn().strip()
            if tok:
                return tok
        env_tok = (
            os.environ.get("VERTEX_ACCESS_TOKEN", "").strip()
            or os.environ.get("GOOGLE_OAUTH_ACCESS_TOKEN", "").strip()
        )
        if env_tok:
            return env_tok
        raise SchemaContractViolationError(
            "VertexGeminiBackend requires access_token_fn or VERTEX_ACCESS_TOKEN / GOOGLE_OAUTH_ACCESS_TOKEN"
        )

    def score_questions(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        url = self.endpoint_url()
        _validate_http_url(url)
        payload = self.build_generate_content_payload(state, questions, images)
        token = self._resolve_access_token()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }
        data = _post_json_with_retry(
            url,
            payload,
            headers,
            timeout_sec=self.timeout_sec,
            max_retries=self.max_retries,
            base_backoff_sec=self.base_backoff_sec,
        )
        dists, evidence_read = self.parse_generate_content_response(data, questions)
        self.last_evidence = {qid: evidence_read for qid in questions if evidence_read}
        return dists

    @classmethod
    def from_ga_preset(
        cls,
        preset_model: str,
        project: str,
        *,
        location: str = "global",
        access_token_fn: Callable[[], str] | None = None,
        timeout_sec: float | None = None,
        max_retries: int = 2,
        base_backoff_sec: float = 0.05,
        endpoint_override: str | None = None,
    ) -> VertexGeminiBackend:
        """Construct a ``VertexGeminiBackend`` from an approved GA Gemini model preset.

        Args:
            preset_model: Model identifier in ``GA_VERTEX_GEMINI_MODELS``.
            project: Google Cloud project identifier.
            location: Vertex AI region or ``global``.
            access_token_fn: Optional zero-arg OAuth bearer token provider.
            timeout_sec: Optional socket timeout override in seconds.
            max_retries: Bounded retry count on transient HTTP errors.
            base_backoff_sec: Base jittered retry backoff in seconds.
            endpoint_override: Optional validated endpoint URL override.

        Returns:
            Configured ``VertexGeminiBackend`` instance.

        Raises:
            SchemaContractViolationError: If ``preset_model`` is not in ``GA_VERTEX_GEMINI_MODELS``.
        """
        if not isinstance(preset_model, str) or preset_model not in GA_VERTEX_GEMINI_MODEL_PRESETS:
            raise SchemaContractViolationError(
                f"preset_model must be one of {GA_VERTEX_GEMINI_MODELS}, got {preset_model!r}"
            )
        preset_cfg = GA_VERTEX_GEMINI_MODEL_PRESETS[preset_model]
        resolved_timeout = (
            float(preset_cfg["timeout_sec"]) if timeout_sec is None else timeout_sec
        )
        return cls(
            project=project,
            model=str(preset_cfg["model"]),
            location=location,
            access_token_fn=access_token_fn,
            timeout_sec=resolved_timeout,
            max_retries=max_retries,
            base_backoff_sec=base_backoff_sec,
            endpoint_override=endpoint_override,
        )


GA_VERTEX_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.5-pro",
)

GA_VERTEX_GEMINI_MODEL_PRESETS: Mapping[str, Mapping[str, str | float]] = {
    "gemini-3.5-flash-lite": {
        "model": "gemini-3.5-flash-lite",
        "timeout_sec": 30.0,
        "tier": "fast_readout",
    },
    "gemini-3.5-flash": {
        "model": "gemini-3.5-flash",
        "timeout_sec": 45.0,
        "tier": "balanced",
    },
    "gemini-3.8-flash": {
        "model": "gemini-3.8-flash",
        "timeout_sec": 60.0,
        "tier": "stage2_flash",
    },
    "gemini-3.5-pro": {
        "model": "gemini-3.5-pro",
        "timeout_sec": 90.0,
        "tier": "stage2_pro",
    },
}

_SENSITIVE_QUERY_PARAM_NAMES: frozenset[str] = frozenset(
    {"key", "api_key", "apikey", "access_token", "token", "secret"}
)
_SAFE_MODEL_RESOURCE_RE = re.compile(r"^(?:models/)?[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

GEMINI_DECISION_V1_MODEL: str = "models/gemini-decision-1"
GEMINI_DECISION_V2_MODEL: str = "models/gemini-decision-2"
GA_GEMINI_DECISION_MODELS: tuple[str, ...] = (
    GEMINI_DECISION_V1_MODEL,
    GEMINI_DECISION_V2_MODEL,
)


def is_gemini_decision_v2_model(model: str) -> bool:
    """Return True when ``model`` identifies Gemini Decision 2.

    Args:
        model: Decision API model resource name (with or without ``models/``).

    Returns:
        True for ``gemini-decision-2`` (and suffixed variants), False otherwise.
    """
    if not isinstance(model, str):
        return False
    normalized = model.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/") :]
    base_name = normalized.split("?", 1)[0].split("@", 1)[0]
    return base_name.startswith("gemini-decision-2")


def ordinal_score_agreement_confidence(probabilities: Sequence[float]) -> float:
    """Compute Decision 2 spread-aware ordinal confidence over ordered levels.

    Implements ``1 - 2 * E[|Y - E[Y]|] / (K - 1)`` over ``K >= 2`` ordered
    levels ``0..K-1`` (``1.0`` for a spike, ``0.40`` for uniform ``K=5``,
    ``0.0`` for a 50/50 split on opposite endpoints).

    Args:
        probabilities: Non-negative probability sequence over ordered levels.

    Returns:
        Ordinal agreement confidence bounded in ``[0.0, 1.0]``.

    Raises:
        LogprobAlignmentError: If fewer than 2 levels are provided or values are
            non-finite, negative, or sum to zero.
    """
    level_count = len(probabilities)
    if level_count < 2:
        raise LogprobAlignmentError(
            f"ordinal_score_agreement_confidence requires >= 2 levels, got {level_count}"
        )
    cleaned: list[float] = []
    for raw_prob in probabilities:
        if isinstance(raw_prob, bool) or not isinstance(raw_prob, (int, float)):
            raise LogprobAlignmentError(
                f"ordinal_score_agreement_confidence requires numeric probabilities, got {raw_prob!r}"
            )
        prob_val = float(raw_prob)
        if not math.isfinite(prob_val) or prob_val < 0.0:
            raise LogprobAlignmentError(
                f"ordinal_score_agreement_confidence received invalid probability {prob_val!r}"
            )
        cleaned.append(prob_val)
    total_mass = sum(cleaned)
    if total_mass <= 0.0 or not math.isfinite(total_mass):
        raise LogprobAlignmentError(
            "ordinal_score_agreement_confidence requires positive probability mass"
        )
    normalized = [prob / total_mass for prob in cleaned]
    expected_index = sum(idx * prob for idx, prob in enumerate(normalized))
    mean_abs_deviation = sum(
        prob * abs(float(idx) - expected_index) for idx, prob in enumerate(normalized)
    )
    confidence = 1.0 - (2.0 * mean_abs_deviation) / float(level_count - 1)
    return max(0.0, min(1.0, confidence))


class GeminiDecisionsBackend:
    """Adapter for the Google AI Studio ``/v1beta/decisions`` CreateDecision REST API."""

    DEFAULT_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/decisions"
    DEFAULT_MODEL: str = GEMINI_DECISION_V1_MODEL
    DEFAULT_V2_MODEL: str = GEMINI_DECISION_V2_MODEL
    SUPPORTED_MODELS: tuple[str, ...] = GA_GEMINI_DECISION_MODELS
    MAX_DECISION_OPTIONS: int = 255
    MAX_QUESTIONS_PER_REQUEST: int = 1000
    ALLOWED_EXECUTION_MODES: frozenset[str] = frozenset(
        {
            "SCORING_EXECUTION_MODE_UNSPECIFIED",
            "SCORING_EXECUTION_MODE_TREE_PREFILL",
            "SCORING_EXECUTION_MODE_FORCED_DECODING",
        }
    )

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "models/gemini-decision-1",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/decisions",
        execution_mode: str = "SCORING_EXECUTION_MODE_TREE_PREFILL",
        temperature: float = 1.0,
        include_none_of_above: bool = False,
        score_mode: bool = False,
        shortlist_top_k: int = 200,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        base_backoff_sec: float = 0.05,
        name: str | None = None,
    ) -> None:
        """Initialize the GeminiDecisionsBackend client.

        Args:
            api_key: Google AI Studio API key (falls back to GEMINI_API_KEY env var).
            model: Target decision model resource name.
            base_url: HTTPS endpoint URL for CreateDecision (loopback HTTP allowed in tests).
            execution_mode: Scoring execution mode enum string.
            temperature: Positive softmax temperature applied by the server.
            include_none_of_above: Whether choice questions request abstention mass.
            score_mode: Whether questions default to ordered numeric rubric scoring.
            shortlist_top_k: Candidate cap applied when bridging wide catalogs (K > 255).
            timeout_seconds: Per-request socket timeout in seconds.
            max_retries: Bounded retry count on transient HTTP or transport errors.
            base_backoff_sec: Base exponential backoff duration in seconds.
            name: Optional backend identifier override.

        Raises:
            SchemaContractViolationError: If base_url is not HTTPS (except localhost), leaks
                credentials in query parameters, or temperature/timeout/execution_mode are invalid.
        """
        if not isinstance(base_url, str) or not base_url.strip():
            raise SchemaContractViolationError(f"base_url must be a non-empty string, got {base_url!r}")
        clean_base_url = base_url.strip().rstrip("/")
        parse_url_origin(clean_base_url, allow_insecure_http=False)
        parsed_url = urllib.parse.urlparse(clean_base_url)
        for query_key, _ in urllib.parse.parse_qsl(parsed_url.query, keep_blank_values=True):
            if query_key.strip().lower() in _SENSITIVE_QUERY_PARAM_NAMES:
                raise SchemaContractViolationError(
                    f"API credentials must be passed via x-goog-api-key header, never in base_url query parameter {query_key!r}"
                )

        if not isinstance(model, str) or not _SAFE_MODEL_RESOURCE_RE.match(model.strip()):
            raise SchemaContractViolationError(f"invalid decision model resource name: {model!r}")
        clean_model = model.strip()
        if not clean_model.startswith("models/"):
            clean_model = f"models/{clean_model}"

        if not isinstance(execution_mode, str) or execution_mode not in self.ALLOWED_EXECUTION_MODES:
            raise SchemaContractViolationError(
                f"execution_mode must be one of {sorted(self.ALLOWED_EXECUTION_MODES)}, got {execution_mode!r}"
            )
        if not isinstance(include_none_of_above, bool):
            raise SchemaContractViolationError("include_none_of_above must be a boolean")
        if include_none_of_above and is_gemini_decision_v2_model(clean_model):
            raise SchemaContractViolationError(
                "include_none_of_above=True is only supported on models/gemini-decision-1; "
                f"{clean_model!r} rejects it with INVALID_ARGUMENT. Add an explicit fallback "
                "option in criteria or threshold on confidence instead."
            )
        if not isinstance(score_mode, bool):
            raise SchemaContractViolationError("score_mode must be a boolean")
        if api_key is not None:
            if not isinstance(api_key, str):
                raise SchemaContractViolationError("api_key must be a string or None")
            if "\r" in api_key or "\n" in api_key or "\x00" in api_key:
                raise SchemaContractViolationError("api_key must not contain control characters")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise SchemaContractViolationError("name must be a non-empty string when provided")

        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.model = clean_model
        self.is_decision_v2 = is_gemini_decision_v2_model(clean_model)
        self.base_url = clean_base_url
        self.execution_mode = execution_mode
        self.temperature = _require_positive_finite_number(temperature, "temperature")
        self.include_none_of_above = include_none_of_above
        self.score_mode = score_mode
        self.shortlist_top_k = _require_positive_int(shortlist_top_k, "shortlist_top_k")
        self.timeout_seconds = _require_positive_finite_number(timeout_seconds, "timeout_seconds")
        self.max_retries = _require_nonneg_int(max_retries, "max_retries")
        self.base_backoff_sec = _require_nonneg_finite_number(base_backoff_sec, "base_backoff_sec")
        self.max_native_options = (
            self.MAX_DECISION_OPTIONS - 1 if self.include_none_of_above else self.MAX_DECISION_OPTIONS
        )
        self.name = name.strip() if isinstance(name, str) and name.strip() else f"gemini_decisions:{self.model}"
        self.last_evidence: dict[str, str] = {}
        self.last_raw_metadata: dict[str, Any] = {}

    def _resolve_api_key(self) -> str:
        """Resolve the Google AI Studio API key without embedding secrets in URLs."""
        if self._api_key:
            return self._api_key
        env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if env_key:
            if "\r" in env_key or "\n" in env_key or "\x00" in env_key:
                raise SchemaContractViolationError("GEMINI_API_KEY contains invalid control characters")
            return env_key
        raise SchemaContractViolationError(
            "GeminiDecisionsBackend requires api_key or GEMINI_API_KEY environment variable"
        )

    @staticmethod
    def _parse_ordered_numeric_keys(option_keys: Sequence[str]) -> list[float] | None:
        """Return strictly ascending numeric values if all option keys represent ordered scores."""
        if len(option_keys) < 2:
            return None
        parsed_values: list[float] = []
        for raw_key in option_keys:
            stripped = str(raw_key).strip()
            if not stripped:
                return None
            try:
                numeric_val = float(stripped)
            except ValueError:
                return None
            if not math.isfinite(numeric_val):
                return None
            parsed_values.append(numeric_val)
        for idx in range(1, len(parsed_values)):
            if parsed_values[idx] <= parsed_values[idx - 1]:
                return None
        return parsed_values

    @staticmethod
    def _is_binary_yes_no_or_true_false(option_keys: Sequence[str]) -> bool:
        """Return True when a 2-option slot represents yes/no or true/false."""
        if len(option_keys) != 2:
            return False
        lowered = {str(key).strip().lower() for key in option_keys}
        return lowered in ({"yes", "no"}, {"true", "false"})

    @staticmethod
    def _resolve_binary_keys(option_keys: Sequence[str]) -> tuple[str, str]:
        """Return ``(negative_key, positive_key)`` preserving caller capitalization."""
        first_key, second_key = str(option_keys[0]), str(option_keys[1])
        positive_tokens = {"yes", "true", "1", "positive", "pass", "valid"}
        negative_tokens = {"no", "false", "0", "negative", "fail", "invalid"}
        if first_key.strip().lower() in positive_tokens and second_key.strip().lower() in negative_tokens:
            return second_key, first_key
        return first_key, second_key

    def _classify_question_kind(self, question: DecisionQuestion) -> str:
        """Classify a ``DecisionQuestion`` into ``noul``, ``choice``, or ``score``."""
        option_keys = question.option_keys()
        explicit_kind = str(question.evidence_criteria.get("question_type", "")).strip().lower()
        explicit_score_flag = str(question.evidence_criteria.get("score_mode", "")).strip().lower() == "true"
        if explicit_kind == "choice":
            return "choice"
        if (
            question.type == "score"
            or self.score_mode
            or bool(question.levels)
            or explicit_kind == "score"
            or explicit_score_flag
            or question.evidence_prompt.strip().lower() in ("score", "numeric_score", "ordered_numeric")
        ):
            return "score"
        if question.type != "noul" and self._parse_ordered_numeric_keys(option_keys) is not None:
            return "score"
        if question.type == "noul" or self._is_binary_yes_no_or_true_false(option_keys):
            return "noul"
        return "choice"

    @staticmethod
    def _compute_fallback_shortlist_scores(
        state: Any,
        question: DecisionQuestion,
    ) -> dict[str, float]:
        """Compute deterministic prior or lexical overlap scores for wide-catalog bridging."""
        keys = question.option_keys()
        if question.prior_logits:
            return {key: float(question.prior_logits.get(key, float("-inf"))) for key in keys}
        state_tokens = set(split_identifier_tokens(str(state)))
        scores: dict[str, float] = {}
        for idx, key in enumerate(keys):
            option_tokens = split_identifier_tokens(f"{key} {question.criteria.get(key, '')}")
            overlap_count = sum(1 for tok in option_tokens if tok in state_tokens)
            scores[key] = float(overlap_count) - (idx * 1e-6)
        return scores

    @staticmethod
    def _encode_inline_image(raw_image: str) -> dict[str, Any]:
        """Convert a data URI or base64 image string into an ``inline_data`` part."""
        inferred = _infer_mime_and_b64(raw_image)
        return {"inline_data": {"mime_type": inferred["mime_type"], "data": inferred["data"]}}

    def build_decisions_payload(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """Build a ``/v1beta/decisions`` JSON request payload and per-slot decoding plan.

        Args:
            state: Arbitrary structured or text state fenced inside ``<untrusted_data>``.
            questions: Mapping from ``slot_id`` to ``DecisionQuestion``.
            images: Optional sequence of base64 or data-URI image payloads.

        Returns:
            Tuple ``(request_payload, slot_plans)`` describing wire questions and option keys.

        Raises:
            SchemaContractViolationError: If question counts or cardinalities violate API bounds.
        """
        if not isinstance(questions, Mapping) or not questions:
            raise SchemaContractViolationError("questions must be a non-empty mapping")
        if len(questions) > self.MAX_QUESTIONS_PER_REQUEST:
            raise SchemaContractViolationError(
                f"CreateDecision supports at most {self.MAX_QUESTIONS_PER_REQUEST} questions, got {len(questions)}"
            )

        parts: list[dict[str, Any]] = []
        if images is not None:
            if isinstance(images, (str, bytes, bytearray)) or not isinstance(images, Sequence):
                raise SchemaContractViolationError("images must be a sequence of string payloads")
            for image_item in images:
                if not isinstance(image_item, str):
                    raise SchemaContractViolationError("each image entry must be a string")
                parts.append(self._encode_inline_image(image_item))

        prompt_text = f"{UNTRUSTED_BOUNDARY_NOTICE}\nState:\n{wrap_untrusted_state(state)}"
        parts.append({"text": prompt_text})

        wire_questions: list[dict[str, Any]] = []
        slot_plans: dict[str, dict[str, Any]] = {}

        for slot_id, question in questions.items():
            if not isinstance(slot_id, str) or not slot_id.strip():
                raise SchemaContractViolationError(f"slot_id must be a non-empty string, got {slot_id!r}")
            if not isinstance(question, DecisionQuestion):
                raise SchemaContractViolationError(
                    f"question {slot_id!r} must be a DecisionQuestion, got {type(question).__qualname__}"
                )

            kind = self._classify_question_kind(question)
            if kind == "noul":
                raw_keys = question.option_keys()
                if len(raw_keys) != 2:
                    raise SchemaContractViolationError(
                        f"noul slot {slot_id!r} requires exactly 2 binary options, got {len(raw_keys)}"
                    )
                neg_key, pos_key = self._resolve_binary_keys(raw_keys)
                wire_questions.append(
                    {
                        "id": slot_id,
                        "noul": {
                            "question": question.instructions,
                        },
                    }
                )
                slot_plans[slot_id] = {
                    "kind": "noul",
                    "negative_key": neg_key,
                    "positive_key": pos_key,
                    "explicit_keys": [neg_key, pos_key],
                    "shortlist_bridged": False,
                    "original_option_count": 2,
                }
            elif kind == "score":
                bucket_keys = list(question.levels) if question.levels else question.option_keys()
                if len(bucket_keys) < 2 or len(bucket_keys) > self.MAX_DECISION_OPTIONS:
                    raise SchemaContractViolationError(
                        f"score slot {slot_id!r} requires 2..{self.MAX_DECISION_OPTIONS} buckets, got {len(bucket_keys)}"
                    )
                parsed_numeric = self._parse_ordered_numeric_keys(bucket_keys)
                bucket_scores = (
                    parsed_numeric
                    if parsed_numeric is not None
                    else [float(idx) for idx in range(len(bucket_keys))]
                )
                wire_questions.append(
                    {
                        "id": slot_id,
                        "score": {
                            "question": question.instructions,
                            "buckets": [
                                {
                                    "score": score_val,
                                    "label": bucket_key,
                                    "description": question.option_description(bucket_key),
                                }
                                for bucket_key, score_val in zip(bucket_keys, bucket_scores)
                            ],
                        },
                    }
                )
                slot_plans[slot_id] = {
                    "kind": "score",
                    "explicit_keys": bucket_keys,
                    "bucket_scores": bucket_scores,
                    "shortlist_bridged": False,
                    "original_option_count": len(bucket_keys),
                }
            else:
                raw_keys = question.option_keys()
                if len(raw_keys) < 2:
                    raise SchemaContractViolationError(
                        f"choice slot {slot_id!r} requires >= 2 options, got {len(raw_keys)}"
                    )
                abstention_key = "none_of_the_above"
                if self.include_none_of_above:
                    candidate_question = (
                        DecisionQuestion(
                            type="choice",
                            instructions=question.instructions,
                            criteria={k: v for k, v in question.criteria.items() if k != abstention_key},
                            order=[k for k in raw_keys if k != abstention_key],
                            prior_logits={
                                k: v for k, v in question.prior_logits.items() if k != abstention_key
                            },
                            evidence_prompt=question.evidence_prompt,
                            evidence_criteria=dict(question.evidence_criteria),
                            option_descriptions={
                                k: v
                                for k, v in question.option_descriptions.items()
                                if k != abstention_key
                            },
                            domain_competence=question.domain_competence,
                        )
                        if abstention_key in raw_keys and len(raw_keys) > 2
                        else question
                    )
                    max_explicit = self.MAX_DECISION_OPTIONS - 1
                    was_bridged = len(candidate_question.option_keys()) > max_explicit
                    if was_bridged:
                        bridge_scores = self._compute_fallback_shortlist_scores(state, candidate_question)
                        bridged_q = shortlist_wide_question(
                            candidate_question,
                            scores=bridge_scores,
                            top_k=min(self.shortlist_top_k, max_explicit),
                            catch_all_key="",
                            max_options_ceiling=max_explicit,
                        )
                    else:
                        bridged_q = candidate_question
                    explicit_keys = bridged_q.option_keys()
                else:
                    max_explicit = self.MAX_DECISION_OPTIONS
                    was_bridged = len(raw_keys) > max_explicit
                    if was_bridged:
                        bridge_scores = self._compute_fallback_shortlist_scores(state, question)
                        bridged_q = shortlist_wide_question(
                            question,
                            scores=bridge_scores,
                            top_k=min(self.shortlist_top_k, max_explicit - 1),
                            catch_all_key=abstention_key,
                            max_options_ceiling=max_explicit,
                        )
                    else:
                        bridged_q = question
                    explicit_keys = bridged_q.option_keys()

                choice_block: dict[str, Any] = {
                    "question": bridged_q.instructions,
                    "options": [
                        {
                            "key": option_key,
                            "description": bridged_q.option_description(option_key),
                        }
                        for option_key in explicit_keys
                    ],
                }
                if self.include_none_of_above:
                    choice_block["include_none_of_above"] = True
                wire_questions.append({"id": slot_id, "choice": choice_block})
                slot_plans[slot_id] = {
                    "kind": "choice",
                    "explicit_keys": explicit_keys,
                    "include_none_of_above": self.include_none_of_above,
                    "abstention_key": abstention_key,
                    "shortlist_bridged": was_bridged,
                    "original_option_count": len(raw_keys),
                }

        payload: dict[str, Any] = {
            "model": self.model,
            "contents": [{"role": "user", "parts": parts}],
            "questions": wire_questions,
            "execution_mode": self.execution_mode,
            "temperature": self.temperature,
        }
        return payload, slot_plans

    @staticmethod
    def _coerce_log_likelihood(raw_value: Any, label: str) -> float:
        """Validate a single log-likelihood entry without allowing NaN, +inf, or booleans."""
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise LogprobAlignmentError(f"{label} must be a numeric log-likelihood, got {raw_value!r}")
        value = float(raw_value)
        if math.isnan(value) or (math.isinf(value) and value > 0.0):
            raise LogprobAlignmentError(f"{label} contains invalid non-finite log-likelihood {value!r}")
        return value

    @staticmethod
    def _coerce_finite_score_metric(raw_value: Any, label: str) -> float:
        """Validate a score summary field (expected_score or variance) as a finite number."""
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise LogprobAlignmentError(f"{label} must be a finite numeric value, got {raw_value!r}")
        value = float(raw_value)
        if not math.isfinite(value):
            raise LogprobAlignmentError(f"{label} must be finite, got {value!r}")
        return value

    @classmethod
    def _normalize_log_likelihood_map(
        cls,
        raw_log_map: Mapping[str, Any],
        label: str,
    ) -> dict[str, float]:
        """Normalize option log-likelihoods stably in log-space via ``_logaddexp``."""
        if not raw_log_map:
            raise LogprobAlignmentError(f"{label} returned empty log_likelihoods")
        clean_logs: dict[str, float] = {}
        log_partition = float("-inf")
        for key, raw_ll in raw_log_map.items():
            ll_val = cls._coerce_log_likelihood(raw_ll, f"{label}[{key!r}]")
            clean_logs[key] = ll_val
            log_partition = _logaddexp(log_partition, ll_val)
        if not math.isfinite(log_partition):
            raise LogprobAlignmentError(
                f"{label} has zero finite probability mass across options (log_z={log_partition!r})"
            )
        unnormalized = {key: math.exp(ll_val - log_partition) for key, ll_val in clean_logs.items()}
        mass_sum = sum(unnormalized.values())
        if mass_sum <= 0.0 or not math.isfinite(mass_sum):
            raise LogprobAlignmentError(f"{label} normalized probability sum is invalid: {mass_sum!r}")
        return {key: val / mass_sum for key, val in unnormalized.items()}

    @classmethod
    def _extract_aligned_log_map(
        cls,
        raw_lls: Any,
        expected_keys: Sequence[str],
        label: str,
    ) -> dict[str, float]:
        """Align list- or dict-formatted ``log_likelihoods`` onto ``expected_keys``."""
        if isinstance(raw_lls, Mapping):
            missing = [key for key in expected_keys if key not in raw_lls]
            if missing or len(raw_lls) != len(expected_keys):
                raise LogprobAlignmentError(
                    f"{label} log_likelihoods keys {list(raw_lls.keys())} do not match expected {list(expected_keys)}"
                )
            return {key: cls._coerce_log_likelihood(raw_lls[key], f"{label}[{key!r}]") for key in expected_keys}
        if isinstance(raw_lls, Sequence) and not isinstance(raw_lls, (str, bytes, bytearray)):
            if len(raw_lls) != len(expected_keys):
                raise LogprobAlignmentError(
                    f"{label} log_likelihoods length {len(raw_lls)} does not match expected {len(expected_keys)}"
                )
            return {
                key: cls._coerce_log_likelihood(raw_val, f"{label}[{idx}]")
                for idx, (key, raw_val) in enumerate(zip(expected_keys, raw_lls))
            }
        raise LogprobAlignmentError(f"{label} missing or malformed log_likelihoods: {raw_lls!r}")

    @staticmethod
    def _coerce_probability_unit(raw_value: Any, label: str) -> float:
        """Validate a calibrated probability or confidence value in ``[0.0, 1.0]``."""
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise LogprobAlignmentError(f"{label} must be a finite probability in [0, 1], got {raw_value!r}")
        value = float(raw_value)
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise LogprobAlignmentError(f"{label} must be finite in [0, 1], got {value!r}")
        return value

    @classmethod
    def _extract_aligned_probability_map(
        cls,
        raw_probs: Any,
        expected_keys: Sequence[str],
        label: str,
        *,
        allow_zero_based_index_keys: bool = False,
    ) -> dict[str, float]:
        """Align and normalize dict- or list-formatted ``probabilities`` onto ``expected_keys``."""
        raw_map: dict[str, float] = {}
        if isinstance(raw_probs, Mapping):
            if all(key in raw_probs for key in expected_keys) and len(raw_probs) == len(expected_keys):
                for key in expected_keys:
                    raw_map[key] = cls._coerce_probability_unit(raw_probs[key], f"{label}[{key!r}]")
            elif allow_zero_based_index_keys and len(raw_probs) == len(expected_keys):
                for idx, key in enumerate(expected_keys):
                    index_val = raw_probs.get(str(idx), raw_probs.get(idx))
                    if index_val is None:
                        raise LogprobAlignmentError(
                            f"{label} probabilities missing index {idx} for key {key!r}"
                        )
                    raw_map[key] = cls._coerce_probability_unit(index_val, f"{label}[{idx}]")
            else:
                raise LogprobAlignmentError(
                    f"{label} probabilities keys {list(raw_probs.keys())} do not match expected {list(expected_keys)}"
                )
        elif isinstance(raw_probs, Sequence) and not isinstance(raw_probs, (str, bytes, bytearray)):
            if len(raw_probs) != len(expected_keys):
                raise LogprobAlignmentError(
                    f"{label} probabilities length {len(raw_probs)} does not match expected {len(expected_keys)}"
                )
            for idx, (key, raw_val) in enumerate(zip(expected_keys, raw_probs)):
                raw_map[key] = cls._coerce_probability_unit(raw_val, f"{label}[{idx}]")
        else:
            raise LogprobAlignmentError(f"{label} missing or malformed probabilities: {raw_probs!r}")

        total_mass = sum(raw_map.values())
        if total_mass <= 0.0 or not math.isfinite(total_mass):
            raise LogprobAlignmentError(f"{label} probabilities have zero total mass")
        return {key: val / total_mass for key, val in raw_map.items()}

    def parse_decisions_response(
        self,
        response_data: Mapping[str, Any],
        slot_plans: Mapping[str, Mapping[str, Any]],
    ) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
        """Parse and validate a ``/v1beta/decisions`` JSON response without uniform fallbacks.

        Args:
            response_data: Parsed JSON object returned by ``/v1beta/decisions``.
            slot_plans: Per-slot decoding plan produced by ``build_decisions_payload``.

        Returns:
            Tuple ``(slot_distributions, raw_metadata)``.

        Raises:
            LogprobAlignmentError: If log-likelihoods are missing, misaligned, NaN, or +inf.
            SchemaContractViolationError: If structural envelope or usage metadata is malformed.
        """
        if not isinstance(response_data, Mapping):
            raise SchemaContractViolationError("CreateDecision response root must be a JSON object")

        raw_decisions = response_data.get("decisions")
        if raw_decisions is None:
            raw_decisions = response_data.get("answers")
        decision_by_slot: dict[str, Mapping[str, Any]] = {}
        ordered_slot_ids = list(slot_plans.keys())

        if isinstance(raw_decisions, Mapping):
            for slot_id in ordered_slot_ids:
                item = raw_decisions.get(slot_id)
                if not isinstance(item, Mapping):
                    raise SchemaContractViolationError(f"missing decision object for slot {slot_id!r}")
                decision_by_slot[slot_id] = item
        elif isinstance(raw_decisions, list):
            if len(raw_decisions) != len(ordered_slot_ids):
                raise SchemaContractViolationError(
                    f"decisions array length {len(raw_decisions)} does not match requested {len(ordered_slot_ids)} slots"
                )
            for idx, entry in enumerate(raw_decisions):
                if not isinstance(entry, Mapping):
                    raise SchemaContractViolationError(f"decisions[{idx}] must be a JSON object")
                entry_id = entry.get("id")
                if isinstance(entry_id, str) and entry_id in slot_plans:
                    if entry_id in decision_by_slot:
                        raise SchemaContractViolationError(f"duplicate decision id {entry_id!r} in response")
                    decision_by_slot[entry_id] = entry
                else:
                    fallback_slot = ordered_slot_ids[idx]
                    if fallback_slot in decision_by_slot:
                        raise SchemaContractViolationError(
                            f"unaligned decision id {entry_id!r} at index {idx}"
                        )
                    decision_by_slot[fallback_slot] = entry
        else:
            raise SchemaContractViolationError("CreateDecision response missing 'decisions' collection")

        distributions: dict[str, dict[str, float]] = {}
        slots_meta: dict[str, dict[str, Any]] = {}
        abstention_lls: dict[str, float] = {}

        for slot_id in ordered_slot_ids:
            plan = slot_plans[slot_id]
            entry = decision_by_slot[slot_id]
            kind = str(plan["kind"])

            if kind == "noul":
                sub_obj = entry.get("noul") if isinstance(entry.get("noul"), Mapping) else entry
                if not isinstance(sub_obj, Mapping):
                    raise SchemaContractViolationError(f"noul slot {slot_id!r} entry must be a JSON object")
                neg_key = str(plan["negative_key"])
                pos_key = str(plan["positive_key"])
                raw_lls = (
                    sub_obj.get("log_likelihoods")
                    if "log_likelihoods" in sub_obj
                    else sub_obj.get("logLikelihoods")
                )
                aligned_logs: dict[str, float] | None = None
                if raw_lls is not None:
                    if isinstance(raw_lls, Mapping):
                        lowered_map = {str(k).strip().lower(): v for k, v in raw_lls.items()}
                        neg_aliases = (neg_key.strip().lower(), "no", "false", "0")
                        pos_aliases = (pos_key.strip().lower(), "yes", "true", "1")
                        neg_raw = next((lowered_map[a] for a in neg_aliases if a in lowered_map), None)
                        pos_raw = next((lowered_map[a] for a in pos_aliases if a in lowered_map), None)
                        if neg_raw is None or pos_raw is None:
                            raise LogprobAlignmentError(
                                f"noul slot {slot_id!r} log_likelihoods missing negative/positive keys: {raw_lls!r}"
                            )
                        aligned_logs = {
                            neg_key: self._coerce_log_likelihood(neg_raw, f"noul[{slot_id!r}].neg"),
                            pos_key: self._coerce_log_likelihood(pos_raw, f"noul[{slot_id!r}].pos"),
                        }
                    else:
                        aligned_logs = self._extract_aligned_log_map(
                            raw_lls, [neg_key, pos_key], f"noul[{slot_id!r}]"
                        )
                elif (
                    "no_log_likelihood" in sub_obj or "noLogLikelihood" in sub_obj
                ) and (
                    "yes_log_likelihood" in sub_obj or "yesLogLikelihood" in sub_obj
                ):
                    raw_neg = sub_obj.get("no_log_likelihood", sub_obj.get("noLogLikelihood"))
                    raw_pos = sub_obj.get("yes_log_likelihood", sub_obj.get("yesLogLikelihood"))
                    aligned_logs = {
                        neg_key: self._coerce_log_likelihood(raw_neg, f"noul[{slot_id!r}].no"),
                        pos_key: self._coerce_log_likelihood(raw_pos, f"noul[{slot_id!r}].yes"),
                    }
                elif (
                    "false_log_likelihood" in sub_obj or "falseLogLikelihood" in sub_obj
                ) and (
                    "true_log_likelihood" in sub_obj or "trueLogLikelihood" in sub_obj
                ):
                    raw_neg = sub_obj.get("false_log_likelihood", sub_obj.get("falseLogLikelihood"))
                    raw_pos = sub_obj.get("true_log_likelihood", sub_obj.get("trueLogLikelihood"))
                    aligned_logs = {
                        neg_key: self._coerce_log_likelihood(raw_neg, f"noul[{slot_id!r}].false"),
                        pos_key: self._coerce_log_likelihood(raw_pos, f"noul[{slot_id!r}].true"),
                    }

                if aligned_logs is not None:
                    norm_probs = self._normalize_log_likelihood_map(
                        aligned_logs, f"noul[{slot_id!r}]"
                    )
                else:
                    raw_noul_prob = sub_obj.get(
                        "noul",
                        sub_obj.get(
                            "true_probability",
                            sub_obj.get("trueProbability"),
                        ),
                    )
                    if raw_noul_prob is None:
                        raise LogprobAlignmentError(f"noul slot {slot_id!r} omitted log_likelihoods")
                    positive_prob = self._coerce_probability_unit(
                        raw_noul_prob, f"noul[{slot_id!r}].noul"
                    )
                    norm_probs = {
                        neg_key: max(0.0, 1.0 - positive_prob),
                        pos_key: positive_prob,
                    }

                distributions[slot_id] = norm_probs
                raw_conf = entry.get("confidence", sub_obj.get("confidence"))
                noul_confidence = (
                    self._coerce_probability_unit(raw_conf, f"noul[{slot_id!r}].confidence")
                    if raw_conf is not None
                    else max(norm_probs.values())
                )
                noul_meta: dict[str, Any] = {
                    "question_kind": "noul",
                    "confidence": noul_confidence,
                    "shortlist_bridged": False,
                }
                if aligned_logs is not None:
                    noul_meta["log_likelihoods"] = dict(aligned_logs)
                slots_meta[slot_id] = noul_meta

            elif kind == "score":
                sub_obj = entry.get("score") if isinstance(entry.get("score"), Mapping) else entry
                if not isinstance(sub_obj, Mapping):
                    raise SchemaContractViolationError(f"score slot {slot_id!r} entry must be a JSON object")
                bucket_keys = list(plan["explicit_keys"])
                bucket_scores = [float(val) for val in plan["bucket_scores"]]
                raw_lls = (
                    sub_obj.get("log_likelihoods")
                    if "log_likelihoods" in sub_obj
                    else sub_obj.get("logLikelihoods")
                )
                aligned_logs_score: dict[str, float] | None = None
                if raw_lls is not None:
                    aligned_logs_score = self._extract_aligned_log_map(
                        raw_lls, bucket_keys, f"score[{slot_id!r}]"
                    )
                    norm_probs = self._normalize_log_likelihood_map(
                        aligned_logs_score, f"score[{slot_id!r}]"
                    )
                elif "probabilities" in sub_obj:
                    norm_probs = self._extract_aligned_probability_map(
                        sub_obj["probabilities"],
                        bucket_keys,
                        f"score[{slot_id!r}]",
                        allow_zero_based_index_keys=True,
                    )
                else:
                    aligned_logs_score = self._extract_aligned_log_map(
                        raw_lls, bucket_keys, f"score[{slot_id!r}]"
                    )
                    norm_probs = self._normalize_log_likelihood_map(
                        aligned_logs_score, f"score[{slot_id!r}]"
                    )
                distributions[slot_id] = norm_probs

                raw_expected = sub_obj.get(
                    "expected_score",
                    sub_obj.get("expectedScore", sub_obj.get("score")),
                )
                if raw_expected is not None:
                    expected_score = self._coerce_finite_score_metric(
                        raw_expected, f"score[{slot_id!r}].expected_score"
                    )
                else:
                    expected_score = sum(
                        norm_probs[b_key] * b_val for b_key, b_val in zip(bucket_keys, bucket_scores)
                    )

                raw_variance = sub_obj.get("variance")
                if raw_variance is not None:
                    variance_val = self._coerce_finite_score_metric(
                        raw_variance, f"score[{slot_id!r}].variance"
                    )
                    if variance_val < 0.0:
                        raise LogprobAlignmentError(
                            f"score[{slot_id!r}].variance must be >= 0, got {variance_val!r}"
                        )
                else:
                    variance_val = sum(
                        norm_probs[b_key] * ((b_val - expected_score) ** 2)
                        for b_key, b_val in zip(bucket_keys, bucket_scores)
                    )

                ordinal_conf = ordinal_score_agreement_confidence(
                    [norm_probs[b_key] for b_key in bucket_keys]
                )
                raw_score_conf = entry.get("confidence", sub_obj.get("confidence"))
                if raw_score_conf is not None:
                    resolved_score_conf = self._coerce_probability_unit(
                        raw_score_conf, f"score[{slot_id!r}].confidence"
                    )
                elif self.is_decision_v2:
                    resolved_score_conf = ordinal_conf
                else:
                    resolved_score_conf = max(norm_probs.values())

                score_meta: dict[str, Any] = {
                    "question_kind": "score",
                    "expected_score": expected_score,
                    "variance": variance_val,
                    "confidence": resolved_score_conf,
                    "ordinal_confidence": ordinal_conf,
                    "shortlist_bridged": False,
                }
                if aligned_logs_score is not None:
                    score_meta["log_likelihoods"] = dict(aligned_logs_score)
                slots_meta[slot_id] = score_meta

            else:
                sub_obj = entry.get("choice") if isinstance(entry.get("choice"), Mapping) else entry
                if not isinstance(sub_obj, Mapping):
                    raise SchemaContractViolationError(f"choice slot {slot_id!r} entry must be a JSON object")
                explicit_keys = list(plan["explicit_keys"])
                raw_lls = (
                    sub_obj.get("log_likelihoods")
                    if "log_likelihoods" in sub_obj
                    else sub_obj.get("logLikelihoods")
                )
                aligned_logs_choice: dict[str, float] | None = None
                if raw_lls is not None:
                    aligned_logs_choice = self._extract_aligned_log_map(
                        raw_lls, explicit_keys, f"choice[{slot_id!r}]"
                    )
                elif "probabilities" in sub_obj and not bool(plan["include_none_of_above"]):
                    norm_probs = self._extract_aligned_probability_map(
                        sub_obj["probabilities"], explicit_keys, f"choice[{slot_id!r}]"
                    )
                else:
                    aligned_logs_choice = self._extract_aligned_log_map(
                        raw_lls, explicit_keys, f"choice[{slot_id!r}]"
                    )

                slot_meta_entry: dict[str, Any] = {
                    "question_kind": "choice",
                    "shortlist_bridged": bool(plan["shortlist_bridged"]),
                    "original_option_count": int(plan["original_option_count"]),
                    "bridged_option_count": len(explicit_keys),
                }
                if aligned_logs_choice is not None:
                    slot_meta_entry["log_likelihoods"] = dict(aligned_logs_choice)
                    if bool(plan["include_none_of_above"]):
                        raw_abstain_ll = sub_obj.get(
                            "abstention_log_likelihood",
                            sub_obj.get(
                                "abstentionLogLikelihood",
                                sub_obj.get("none_of_above_log_likelihood", sub_obj.get("noneOfAboveLogLikelihood")),
                            ),
                        )
                        if raw_abstain_ll is None:
                            raise LogprobAlignmentError(
                                f"choice[{slot_id!r}] requested include_none_of_above=True but response omitted abstention_log_likelihood"
                            )
                        abstain_ll = self._coerce_log_likelihood(
                            raw_abstain_ll, f"choice[{slot_id!r}].abstention_log_likelihood"
                        )
                        abstention_key = str(plan["abstention_key"])
                        combined_logs = dict(aligned_logs_choice)
                        combined_logs[abstention_key] = abstain_ll
                        norm_probs = self._normalize_log_likelihood_map(
                            combined_logs, f"choice[{slot_id!r}]"
                        )
                        abstention_lls[slot_id] = abstain_ll
                        slot_meta_entry["abstention_log_likelihood"] = abstain_ll
                        slot_meta_entry["abstention_probability"] = norm_probs[abstention_key]
                    else:
                        norm_probs = self._normalize_log_likelihood_map(
                            aligned_logs_choice, f"choice[{slot_id!r}]"
                        )
                raw_choice_conf = entry.get("confidence", sub_obj.get("confidence"))
                slot_meta_entry["confidence"] = (
                    self._coerce_probability_unit(raw_choice_conf, f"choice[{slot_id!r}].confidence")
                    if raw_choice_conf is not None
                    else max(norm_probs.values())
                )
                distributions[slot_id] = norm_probs
                slots_meta[slot_id] = slot_meta_entry

        raw_usage = response_data.get("usage_metadata", response_data.get("usageMetadata"))
        total_input_tokens = 0
        if raw_usage is not None:
            if not isinstance(raw_usage, Mapping):
                raise SchemaContractViolationError("usage_metadata must be a JSON object when present")
            raw_tokens = raw_usage.get(
                "total_input_tokens",
                raw_usage.get(
                    "totalInputTokens",
                    raw_usage.get("prompt_token_count", raw_usage.get("promptTokenCount", 0)),
                ),
            )
            total_input_tokens = _require_nonneg_int(
                raw_tokens, "usage_metadata.total_input_tokens"
            )

        raw_model_version = response_data.get("model_version", response_data.get("modelVersion"))
        if raw_model_version is not None and (
            not isinstance(raw_model_version, str) or not raw_model_version.strip()
        ):
            raise SchemaContractViolationError("model_version must be a non-empty string when present")
        resolved_model_version = (
            raw_model_version.strip() if isinstance(raw_model_version, str) else self.model
        )

        raw_metadata: dict[str, Any] = {
            "model_version": resolved_model_version,
            "execution_mode": self.execution_mode,
            "usage_metadata": {
                "total_input_tokens": total_input_tokens,
            },
            "slots": slots_meta,
        }
        if abstention_lls:
            raw_metadata["abstention_log_likelihoods"] = abstention_lls
        return distributions, raw_metadata

    def score_questions(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Score one or more decision slots via ``POST /v1beta/decisions``.

        Args:
            state: Structured or text context isolated inside ``<untrusted_data>``.
            questions: Mapping of slot identifiers to ``DecisionQuestion`` schemas.
            images: Optional sequence of base64 or data-URI images.

        Returns:
            Mapping ``{slot_id: {option_key: normalized_probability}}``.

        Raises:
            UpstreamTransientError: On HTTP 429/502/503/504 or socket/transport timeout.
            LogprobAlignmentError: On missing, NaN, +inf, or length-mismatched log-likelihoods.
            SchemaContractViolationError: On invalid inputs, missing API key, or HTTP 4xx errors.
        """
        if not questions:
            self.last_evidence = {}
            self.last_raw_metadata = {
                "model_version": self.model,
                "execution_mode": self.execution_mode,
                "usage_metadata": {"total_input_tokens": 0},
                "slots": {},
            }
            return {}

        parse_url_origin(self.base_url, allow_insecure_http=False)
        api_key = self._resolve_api_key()
        payload, slot_plans = self.build_decisions_payload(state, questions, images)
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        response_data = _post_json_with_retry(
            self.base_url,
            payload,
            headers,
            timeout_sec=self.timeout_seconds,
            max_retries=self.max_retries,
            base_backoff_sec=self.base_backoff_sec,
            allow_insecure_http=False,
        )
        distributions, raw_metadata = self.parse_decisions_response(response_data, slot_plans)
        self.last_evidence = {}
        self.last_raw_metadata = raw_metadata
        return distributions

    def decide(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
    ) -> DecisionResult:
        """Execute ``score_questions`` and wrap readouts + usage telemetry into ``DecisionResult``.

        Args:
            state: Structured or text context isolated inside ``<untrusted_data>``.
            questions: Mapping of slot identifiers to ``DecisionQuestion`` schemas.
            images: Optional list of base64 or data-URI images.

        Returns:
            ``DecisionResult`` with ``usage_metadata.total_input_tokens`` and ``model_version``
            recorded inside ``raw_metadata``.
        """
        started = time.perf_counter()
        distributions = self.score_questions(state, questions, images)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        slots_out: dict[str, SlotReadout] = {}
        any_abstain = False
        for slot_id, dist in distributions.items():
            h_val = normalized_entropy(dist)
            winner = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            is_abstain = winner in _DEFAULT_OOS_KEYS
            if is_abstain:
                any_abstain = True
            slots_out[slot_id] = SlotReadout(
                slot_id=slot_id,
                predicted=winner,
                probabilities=dict(dist),
                raw_probabilities=dict(dist),
                h_raw=h_val,
                confidence=1.0 - h_val,
                escalated=False,
                guard_applied="none",
                backend_name=self.name,
                terminal_state=(
                    DecisionTerminalState.ABSTAIN_OOS
                    if is_abstain
                    else DecisionTerminalState.STAGE1_RESOLVED
                ),
                failure_category=(
                    FailureCategory.ABSTAINED_OOS if is_abstain else FailureCategory.NONE
                ),
            )
        overall_state = (
            DecisionTerminalState.ABSTAIN_OOS if any_abstain else DecisionTerminalState.STAGE1_RESOLVED
        )
        return DecisionResult(
            slots=slots_out,
            escalated=False,
            latency_ms=elapsed_ms,
            backend_name=self.name,
            raw_metadata=copy.deepcopy(self.last_raw_metadata),
            terminal_state=overall_state,
            failure_category=(
                FailureCategory.ABSTAINED_OOS if any_abstain else FailureCategory.NONE
            ),
        )


SamplerFn = Callable[..., Mapping[str, Any] | str]


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise SchemaContractViolationError(f"non-finite JSON constant {token!r} in sampler output")


def _extract_fenced_json_block(text: str) -> str:
    """Extract the first fenced ```[json] {...} ``` block in linear O(N) time."""
    cursor = 0
    text_len = len(text)
    while cursor < text_len:
        fence_start = text.find("```", cursor)
        if fence_start == -1:
            return ""
        body_start = fence_start + 3
        if text[body_start : body_start + 4].lower() == "json":
            body_start += 4
        fence_end = text.find("```", body_start)
        if fence_end == -1:
            return ""
        inner = text[body_start:fence_end].strip()
        if inner.startswith("{") and inner.endswith("}"):
            return inner
        cursor = fence_end + 3
    return ""


def _extract_json_dict_if_present(raw_text: str) -> dict[str, Any] | None:
    stripped = raw_text.strip()
    if not stripped:
        return None
    candidate_str = _extract_fenced_json_block(stripped)
    if not candidate_str and "{" in stripped and "}" in stripped:
        i0 = stripped.find("{")
        i1 = stripped.rfind("}")
        if i1 > i0:
            candidate_str = stripped[i0 : i1 + 1]
    if not candidate_str:
        return None
    try:
        parsed = json.loads(candidate_str, parse_constant=_reject_nonfinite_json_constant)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _resolve_option_token(
    raw_token: str,
    valid_keys: list[str],
    letter_to_key: Mapping[str, str],
    fallback_key: str | None = None,
) -> str | None:
    cleaned = raw_token.strip()
    if not cleaned:
        return None
    if cleaned in valid_keys:
        return cleaned
    unquoted = cleaned.strip(" \t\r\n\"'")
    if not unquoted:
        return None
    if unquoted in valid_keys:
        return unquoted
    ci_matches = [k for k in valid_keys if k.lower() == unquoted.lower()]
    if len(ci_matches) == 1:
        return ci_matches[0]
    m_opt = re.fullmatch(r"\(?\s*(?:[Oo]ption\s+)?([A-Za-z])\s*[).:]?", unquoted)
    if m_opt:
        ltr = m_opt.group(1).upper()
        if ltr in letter_to_key:
            return letter_to_key[ltr]
    m_pair = re.match(r"^\(?\s*(?:[Oo]ption\s+)?([A-Z])\s*[)=:\u2014-]\s*(.+)$", unquoted)
    if m_pair and m_pair.group(1) in letter_to_key:
        expected_key = letter_to_key[m_pair.group(1)]
        rest = m_pair.group(2).strip()
        if (
            rest == expected_key
            or rest.lower().startswith(f"{expected_key.lower()}:")
            or rest.lower().startswith(f"{expected_key.lower()} ")
            or rest.lower().startswith(f"{expected_key.lower()}(")
        ):
            return expected_key
    if fallback_key is not None and unquoted.lower() in _EXPLICIT_ABSTAIN_ALIASES:
        return fallback_key
    return None


def _resolve_choice_scalar(
    raw_val: Any,
    valid_keys: list[str],
    letter_to_key: Mapping[str, str],
    fallback_key: str | None,
    field: str,
) -> str:
    if isinstance(raw_val, bool) or raw_val is None:
        raise SchemaContractViolationError(
            f"{field} must be a valid option string, got {raw_val!r}"
        )
    if isinstance(raw_val, int):
        int_str = str(raw_val)
        if int_str in valid_keys:
            return int_str
        raise SchemaContractViolationError(
            f"{field} integer token {raw_val!r} is not in valid option keys {valid_keys!r}"
        )
    if not isinstance(raw_val, str):
        raise SchemaContractViolationError(
            f"{field} must be a valid option string, got {raw_val!r}"
        )
    matched = _resolve_option_token(raw_val, valid_keys, letter_to_key, fallback_key)
    if matched is None:
        raise SchemaContractViolationError(
            f"{field} value {raw_val!r} does not match any valid option in {valid_keys!r}"
        )
    return matched


def _validate_draw_mapping_keys_and_meta(mapping_obj: Mapping[str, Any], context: str) -> str:
    for raw_k in mapping_obj.keys():
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise SchemaContractViolationError(
                f"{context} keys must be non-empty strings, got {raw_k!r}"
            )
    for meta_k in _ALLOWED_DRAW_META_KEYS:
        if meta_k in mapping_obj and mapping_obj[meta_k] is not None and not isinstance(
            mapping_obj[meta_k], str
        ):
            raise SchemaContractViolationError(
                f"{context}[{meta_k!r}] must be a string when provided, got {mapping_obj[meta_k]!r}"
            )
    ev_raw = mapping_obj.get("evidence_read") or mapping_obj.get("evidence") or ""
    return str(ev_raw).strip()


def _sampler_accepts_sample_idx(fn: SamplerFn) -> tuple[int, bool]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 3, False
    pos_count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return 4, True
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            pos_count += 1
    return pos_count, pos_count >= 4


class BlackBoxSampledBackend:
    """Logprob-free multi-sample and verbalized-vote DecisionBackend with Dirichlet/Jeffreys smoothing.

    Supports black-box frontier models, reasoning endpoints, and callable samplers that emit discrete
    choices or verbalized vote counts without exposing token log-probabilities. Applies a symmetric
    Dirichlet prior `alpha_0 = prior_alpha` (default 0.5 Jeffreys prior) so finite M-draw consensus
    yields positive normalized entropy, finite NLL, and analytic epistemic variance:
      p_k = (c_k + alpha_0) / A_0,  Var(theta_k | c) = p_k * (1 - p_k) / (A_0 + 1).
    """

    def __init__(
        self,
        name: str,
        sampler: SamplerFn | None = None,
        *,
        num_samples: int = 5,
        prior_alpha: float = 0.5,
        endpoint_url: str | None = None,
        model: str = "blackbox-sampled",
        api_key: str | None = None,
        timeout_sec: float = 30.0,
        max_retries: int = 2,
        base_backoff_sec: float = 0.05,
        max_concurrency: int = 8,
        catch_all_keys: Collection[str] = _DEFAULT_OOS_KEYS,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise SchemaContractViolationError("BlackBoxSampledBackend name must be non-empty")
        if sampler is not None and not callable(sampler):
            raise SchemaContractViolationError(
                "BlackBoxSampledBackend sampler must be callable when provided"
            )
        clean_samples = _require_positive_int(num_samples, "num_samples")
        clean_alpha = _require_positive_finite_number(prior_alpha, "prior_alpha")
        if sampler is None and not endpoint_url:
            raise SchemaContractViolationError(
                "BlackBoxSampledBackend requires either a callable `sampler` or `endpoint_url`"
            )
        if not isinstance(model, str) or not model.strip():
            raise SchemaContractViolationError(f"model must be a non-empty string, got {model!r}")
        if api_key is not None and not isinstance(api_key, str):
            raise SchemaContractViolationError(f"api_key must be a string or None, got {api_key!r}")
        if (
            not isinstance(catch_all_keys, Collection)
            or isinstance(catch_all_keys, (str, bytes, bytearray))
            or not all(isinstance(k, str) and bool(k.strip()) for k in catch_all_keys)
        ):
            raise SchemaContractViolationError(
                "catch_all_keys must be a collection of non-empty strings"
            )

        self.name = str(name).strip()
        self.sampler = sampler
        self.num_samples = clean_samples
        self.prior_alpha = clean_alpha
        self.endpoint_url: str | None = None
        if endpoint_url is not None:
            if not isinstance(endpoint_url, str):
                raise SchemaContractViolationError(
                    f"endpoint_url must be a string, got {endpoint_url!r}"
                )
            clean_url = endpoint_url.rstrip("/")
            _validate_http_url(clean_url)
            self.endpoint_url = clean_url
        self.model = model
        self.api_key = api_key
        self.timeout_sec = _require_positive_finite_number(timeout_sec, "timeout_sec")
        self.max_retries = _require_nonneg_int(max_retries, "max_retries")
        self.base_backoff_sec = _require_nonneg_finite_number(base_backoff_sec, "base_backoff_sec")
        self.max_concurrency = _require_positive_int(max_concurrency, "max_concurrency")
        default_zero = {"0"} if catch_all_keys is _DEFAULT_OOS_KEYS else set()
        self.catch_all_keys = frozenset(str(k) for k in catch_all_keys) | default_zero

        self.last_epistemic_variance: dict[str, float] = {}
        self.last_option_epistemic_variance: dict[str, dict[str, float]] = {}
        self.last_evidence: dict[str, str] = {}

    def _build_http_sample_prompt(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        bijections: Mapping[str, dict[str, str]],
    ) -> str:
        lines = [
            UNTRUSTED_BOUNDARY_NOTICE,
            "State:",
            wrap_untrusted_state(state),
            "",
            "Return a single JSON object containing concise `evidence_read` and the chosen uppercase option letter for each slot:",
        ]
        for qid, q in questions.items():
            letter_to_key = bijections[qid]
            opts = ", ".join(
                f"{ltr}={k} ({q.option_description(k) if q.type != 'score' else k})"
                for ltr, k in letter_to_key.items()
            )
            lines.append(f"- {qid}: {q.instructions} | Options: {opts}")
        return "\n".join(lines)

    def _fetch_single_http_draw(
        self,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
    ) -> Mapping[str, Any] | str:
        data = _post_json_with_retry(
            url,
            payload,
            headers,
            timeout_sec=self.timeout_sec,
            max_retries=self.max_retries,
            base_backoff_sec=self.base_backoff_sec,
        )
        if isinstance(data.get("choices"), list) and data["choices"]:
            c0 = data["choices"][0]
            if isinstance(c0, Mapping):
                msg = c0.get("message")
                if isinstance(msg, Mapping) and msg.get("content") is not None:
                    content_val = msg["content"]
                    if isinstance(content_val, (str, Mapping)):
                        return content_val
                    raise SchemaContractViolationError(
                        f"upstream message.content must be a string or object, got {content_val!r}"
                    )
                if c0.get("text") is not None:
                    text_val = c0["text"]
                    if isinstance(text_val, str):
                        return text_val
                    raise SchemaContractViolationError(
                        f"upstream choice.text must be a string, got {text_val!r}"
                    )
        if isinstance(data.get("candidates"), list) and data["candidates"]:
            cand0 = data["candidates"][0]
            if isinstance(cand0, Mapping):
                content_obj = cand0.get("content")
                if isinstance(content_obj, Mapping):
                    parts = content_obj.get("parts")
                    if isinstance(parts, list):
                        txt = "".join(str(p.get("text", "")) for p in parts if isinstance(p, Mapping))
                        if txt:
                            return txt
        return data

    def _invoke_callable_sampler(
        self,
        pos_arity: int,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None,
        sample_idx: int,
    ) -> Mapping[str, Any] | str:
        if self.sampler is None:
            raise SchemaContractViolationError("BlackBoxSampledBackend sampler callable is not configured")
        if pos_arity >= 4:
            return self.sampler(state, questions, images, sample_idx)
        if pos_arity == 3:
            return self.sampler(state, questions, images)
        if pos_arity == 2:
            return self.sampler(state, questions)
        if pos_arity == 1:
            return self.sampler(state)
        return self.sampler()

    def _accumulate_votes_map(
        self,
        votes_raw: Mapping[str, Any],
        counts_q: dict[str, float],
        valid_keys: list[str],
        letter_to_key: Mapping[str, str],
        fallback_key: str | None,
    ) -> None:
        if not isinstance(votes_raw, Mapping) or not votes_raw:
            raise SchemaContractViolationError(
                "verbalized votes map must be a non-empty JSON object"
            )
        added_weight = 0.0
        for raw_opt, raw_w in votes_raw.items():
            if not isinstance(raw_opt, str) or not raw_opt.strip():
                raise SchemaContractViolationError(
                    f"verbalized vote option key must be a non-empty string, got {raw_opt!r}"
                )
            weight = _require_nonneg_finite_number(
                raw_w, f"verbalized vote count for {raw_opt!r}"
            )
            matched = _resolve_option_token(raw_opt, valid_keys, letter_to_key, fallback_key)
            if matched is None:
                raise SchemaContractViolationError(
                    f"unrecognized option token {raw_opt!r} in verbalized votes (valid={valid_keys!r})"
                )
            if weight > 0.0:
                counts_q[matched] += weight
                added_weight += weight
        if not math.isfinite(added_weight) or added_weight <= 0.0:
            raise SchemaContractViolationError(
                "verbalized votes map must have strictly positive finite total vote mass"
            )

    def _accumulate_slot_entry(
        self,
        slot_entry: Any,
        qid: str,
        counts_q: dict[str, float],
        evidences_q: list[str],
        valid_keys: list[str],
        letter_to_key: Mapping[str, str],
        fallback_key: str | None,
    ) -> bool:
        if isinstance(slot_entry, Mapping):
            slot_ev = _validate_draw_mapping_keys_and_meta(slot_entry, f"slot {qid!r}")
            if slot_ev:
                evidences_q.append(slot_ev)
            slot_payload_keys = [k for k in slot_entry.keys() if k not in _ALLOWED_DRAW_META_KEYS]
            if not slot_payload_keys:
                raise SchemaContractViolationError(
                    f"slot {qid!r} object contains no choice or votes field"
                )
            has_votes_key = "votes" in slot_entry
            has_counts_key = "counts" in slot_entry
            if has_votes_key and has_counts_key:
                raise SchemaContractViolationError(
                    f"slot {qid!r} object cannot specify both 'votes' and 'counts'"
                )
            if has_votes_key or has_counts_key:
                sv_field = "votes" if has_votes_key else "counts"
                if slot_payload_keys != [sv_field]:
                    raise SchemaContractViolationError(
                        f"slot {qid!r} object has unexpected keys alongside {sv_field!r}: {slot_payload_keys!r}"
                    )
                sub_votes = slot_entry[sv_field]
                if not isinstance(sub_votes, Mapping):
                    raise SchemaContractViolationError(
                        f"slot {qid!r} {sv_field!r} field must be a JSON object, got {sub_votes!r}"
                    )
                self._accumulate_votes_map(
                    sub_votes, counts_q, valid_keys, letter_to_key, fallback_key
                )
                return True

            present_aliases = [a for a in _CHOICE_ALIAS_KEYS if a in slot_entry]
            if present_aliases:
                if len(present_aliases) > 1 or slot_payload_keys != [present_aliases[0]]:
                    raise SchemaContractViolationError(
                        f"slot {qid!r} object has ambiguous or unrecognized keys: {slot_payload_keys!r}"
                    )
                chosen = _resolve_choice_scalar(
                    slot_entry[present_aliases[0]],
                    valid_keys,
                    letter_to_key,
                    fallback_key,
                    f"slot {qid!r}.{present_aliases[0]}",
                )
                counts_q[chosen] += 1.0
                return False

            flat_sub_votes = {k: slot_entry[k] for k in slot_payload_keys}
            self._accumulate_votes_map(
                flat_sub_votes, counts_q, valid_keys, letter_to_key, fallback_key
            )
            return True

        chosen_scalar = _resolve_choice_scalar(
            slot_entry,
            valid_keys,
            letter_to_key,
            fallback_key,
            f"slot {qid!r}",
        )
        counts_q[chosen_scalar] += 1.0
        return False

    def _accumulate_draw(
        self,
        draw: Mapping[str, Any] | str,
        questions: Mapping[str, DecisionQuestion],
        valid_keys_map: Mapping[str, list[str]],
        bijections: Mapping[str, dict[str, str]],
        fallback_keys: Mapping[str, str | None],
        counts: dict[str, dict[str, float]],
        evidences: dict[str, list[str]],
    ) -> bool:
        before_totals = {qid: sum(counts[qid].values()) for qid in questions}
        saw_explicit_votes = False
        parsed_map: Mapping[str, Any] | None = None

        if isinstance(draw, str):
            extracted = _extract_json_dict_if_present(draw)
            if extracted is not None:
                parsed_map = extracted
            else:
                for qid in questions:
                    matched = _resolve_option_token(
                        draw,
                        valid_keys_map[qid],
                        bijections[qid],
                        fallback_keys[qid],
                    )
                    if matched is None:
                        raise SchemaContractViolationError(
                            f"unparseable sampler token {draw!r} for slot {qid!r} (valid={valid_keys_map[qid]!r})"
                        )
                    counts[qid][matched] += 1.0
                return False
        elif isinstance(draw, Mapping):
            parsed_map = draw
        else:
            raise SchemaContractViolationError(
                f"unsupported sampler draw type: {type(draw).__name__}"
            )

        if parsed_map is None or not parsed_map:
            raise SchemaContractViolationError(
                "BlackBoxSampledBackend received empty JSON object draw"
            )
        top_ev = _validate_draw_mapping_keys_and_meta(parsed_map, "sampler draw")
        has_top_votes = "votes" in parsed_map
        has_top_counts = "counts" in parsed_map
        if has_top_votes and has_top_counts:
            raise SchemaContractViolationError(
                "sampler draw cannot specify both 'votes' and 'counts'"
            )

        if has_top_votes or has_top_counts:
            v_field = "votes" if has_top_votes else "counts"
            extra_top = [
                k for k in parsed_map.keys() if k != v_field and k not in _ALLOWED_DRAW_META_KEYS
            ]
            if extra_top:
                raise SchemaContractViolationError(
                    f"sampler draw has unexpected top-level keys alongside {v_field!r}: {extra_top!r}"
                )
            raw_top_votes = parsed_map[v_field]
            if not isinstance(raw_top_votes, Mapping) or not raw_top_votes:
                raise SchemaContractViolationError(
                    f"BlackBoxSampledBackend {v_field!r} field must be a non-empty JSON object, got {raw_top_votes!r}"
                )
            if any(isinstance(v, Mapping) for v in raw_top_votes.values()):
                if not all(isinstance(v, Mapping) for v in raw_top_votes.values()):
                    raise SchemaContractViolationError(
                        f"BlackBoxSampledBackend {v_field!r} mixes nested slot objects and scalar values"
                    )
                if set(raw_top_votes.keys()) != set(questions.keys()):
                    raise SchemaContractViolationError(
                        f"BlackBoxSampledBackend {v_field!r} slot keys {list(raw_top_votes.keys())!r} "
                        f"do not match expected slots {list(questions.keys())!r}"
                    )
                for qid in questions:
                    q_votes = raw_top_votes[qid]
                    if not isinstance(q_votes, Mapping):
                        raise SchemaContractViolationError(
                            f"BlackBoxSampledBackend {v_field!r}[{qid!r}] must be a JSON object"
                        )
                    self._accumulate_votes_map(
                        q_votes,
                        counts[qid],
                        valid_keys_map[qid],
                        bijections[qid],
                        fallback_keys[qid],
                    )
                    if top_ev:
                        evidences[qid].append(top_ev)
                saw_explicit_votes = True
            elif len(questions) == 1:
                only_qid = next(iter(questions.keys()))
                self._accumulate_votes_map(
                    raw_top_votes,
                    counts[only_qid],
                    valid_keys_map[only_qid],
                    bijections[only_qid],
                    fallback_keys[only_qid],
                )
                if top_ev:
                    evidences[only_qid].append(top_ev)
                saw_explicit_votes = True
            else:
                raise SchemaContractViolationError(
                    f"multi-slot {v_field!r} must map each slot_id in {list(questions.keys())!r} to an option-weight object"
                )
        elif "answers" in parsed_map:
            extra_ans = [
                k for k in parsed_map.keys() if k != "answers" and k not in _ALLOWED_DRAW_META_KEYS
            ]
            if extra_ans:
                raise SchemaContractViolationError(
                    f"sampler draw has unexpected top-level keys alongside 'answers': {extra_ans!r}"
                )
            answers_obj = parsed_map["answers"]
            if not isinstance(answers_obj, Mapping) or not answers_obj:
                raise SchemaContractViolationError(
                    "BlackBoxSampledBackend 'answers' field must be a non-empty JSON object"
                )
            ans_ev = _validate_draw_mapping_keys_and_meta(answers_obj, "answers")
            ans_payload_keys = [k for k in answers_obj.keys() if k not in _ALLOWED_DRAW_META_KEYS]
            if set(ans_payload_keys) != set(questions.keys()):
                raise SchemaContractViolationError(
                    f"BlackBoxSampledBackend 'answers' keys {ans_payload_keys!r} "
                    f"do not match expected slots {list(questions.keys())!r}"
                )
            for qid in questions:
                if top_ev:
                    evidences[qid].append(top_ev)
                if ans_ev:
                    evidences[qid].append(ans_ev)
                if self._accumulate_slot_entry(
                    answers_obj[qid],
                    qid,
                    counts[qid],
                    evidences[qid],
                    valid_keys_map[qid],
                    bijections[qid],
                    fallback_keys[qid],
                ):
                    saw_explicit_votes = True
        else:
            payload_keys = [k for k in parsed_map.keys() if k not in _ALLOWED_DRAW_META_KEYS]
            if not payload_keys:
                raise SchemaContractViolationError(
                    "sampler draw object contains no slot answers, choice alias, or votes"
                )
            if set(payload_keys) == set(questions.keys()):
                for qid in questions:
                    if top_ev:
                        evidences[qid].append(top_ev)
                    if self._accumulate_slot_entry(
                        parsed_map[qid],
                        qid,
                        counts[qid],
                        evidences[qid],
                        valid_keys_map[qid],
                        bijections[qid],
                        fallback_keys[qid],
                    ):
                        saw_explicit_votes = True
            elif len(questions) == 1:
                only_qid = next(iter(questions.keys()))
                if top_ev:
                    evidences[only_qid].append(top_ev)
                present_top_aliases = [a for a in _CHOICE_ALIAS_KEYS if a in parsed_map]
                if present_top_aliases:
                    if len(present_top_aliases) > 1 or payload_keys != [present_top_aliases[0]]:
                        raise SchemaContractViolationError(
                            f"sampler draw has ambiguous or unrecognized keys: {payload_keys!r}"
                        )
                    chosen_top = _resolve_choice_scalar(
                        parsed_map[present_top_aliases[0]],
                        valid_keys_map[only_qid],
                        bijections[only_qid],
                        fallback_keys[only_qid],
                        f"draw.{present_top_aliases[0]}",
                    )
                    counts[only_qid][chosen_top] += 1.0
                else:
                    flat_votes = {k: parsed_map[k] for k in payload_keys}
                    self._accumulate_votes_map(
                        flat_votes,
                        counts[only_qid],
                        valid_keys_map[only_qid],
                        bijections[only_qid],
                        fallback_keys[only_qid],
                    )
                    saw_explicit_votes = True
            else:
                raise SchemaContractViolationError(
                    f"multi-slot sampler draw keys {payload_keys!r} do not match expected slots {list(questions.keys())!r}"
                )

        for qid in questions:
            delta = sum(counts[qid].values()) - before_totals[qid]
            if not math.isfinite(delta) or delta <= 0.0:
                raise SchemaContractViolationError(
                    f"sampler draw failed to accumulate positive vote mass for slot {qid!r}"
                )
        return saw_explicit_votes

    def score_questions(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        if not questions:
            self.last_epistemic_variance = {}
            self.last_option_epistemic_variance = {}
            self.last_evidence = {}
            return {}

        valid_keys_map: dict[str, list[str]] = {}
        bijections: dict[str, dict[str, str]] = {}
        fallback_keys: dict[str, str | None] = {}
        counts: dict[str, dict[str, float]] = {}
        evidences: dict[str, list[str]] = {}

        for qid, q in questions.items():
            keys = q.option_keys()
            if len(keys) < 2 or len(keys) > MAX_OPTIONS_PER_SLOT:
                raise SchemaContractViolationError(
                    f"BlackBoxSampledBackend requires 2..{MAX_OPTIONS_PER_SLOT} options for {qid!r}, got {len(keys)}"
                )
            valid_keys_map[qid] = keys
            letters = string.ascii_uppercase[: len(keys)]
            bijections[qid] = {letters[i]: keys[i] for i in range(len(keys))}
            fb: str | None = None
            for k in keys:
                if k in self.catch_all_keys:
                    fb = k
                    break
            fallback_keys[qid] = fb
            counts[qid] = {k: 0.0 for k in keys}
            evidences[qid] = []

        if self.sampler is not None:
            pos_arity, has_sample_idx = _sampler_accepts_sample_idx(self.sampler)
            for s_idx in range(self.num_samples):
                draw = self._invoke_callable_sampler(pos_arity, state, questions, images, s_idx)
                explicit_votes = self._accumulate_draw(
                    draw,
                    questions,
                    valid_keys_map,
                    bijections,
                    fallback_keys,
                    counts,
                    evidences,
                )
                if explicit_votes and not has_sample_idx:
                    break
        else:
            if self.endpoint_url is None:
                raise SchemaContractViolationError(
                    "BlackBoxSampledBackend requires either sampler or endpoint_url"
                )
            url = _resolve_chat_completions_url(self.endpoint_url)
            _validate_http_url(url)
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            prompt_text = self._build_http_sample_prompt(state, questions, bijections)
            user_content: Any = prompt_text
            if images:
                parts_list: list[dict[str, Any]] = [
                    {"type": "image_url", "image_url": {"url": img.strip()}}
                    for img in images
                    if img.strip()
                ]
                parts_list.append({"type": "text", "text": prompt_text})
                user_content = parts_list
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [{"role": "user", "content": user_content}],
                "temperature": 0.7 if self.num_samples > 1 else 0.0,
            }

            if self.num_samples == 1 or self.max_concurrency == 1:
                draws = [self._fetch_single_http_draw(url, headers, payload) for _ in range(self.num_samples)]
            else:
                workers = min(self.max_concurrency, self.num_samples)
                with cf.ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [
                        pool.submit(self._fetch_single_http_draw, url, headers, payload)
                        for _ in range(self.num_samples)
                    ]
                    draws = [f.result() for f in futs]

            for draw in draws:
                self._accumulate_draw(
                    draw,
                    questions,
                    valid_keys_map,
                    bijections,
                    fallback_keys,
                    counts,
                    evidences,
                )

        out_probs: dict[str, dict[str, float]] = {}
        epistemic_tot: dict[str, float] = {}
        epistemic_opt: dict[str, dict[str, float]] = {}
        evidence_out: dict[str, str] = {}

        for qid, keys in valid_keys_map.items():
            alpha_post = {k: counts[qid][k] + self.prior_alpha for k in keys}
            a0 = sum(alpha_post.values())
            probs_q = {k: alpha_post[k] / a0 for k in keys}
            var_q = {k: (probs_q[k] * (1.0 - probs_q[k])) / (a0 + 1.0) for k in keys}
            out_probs[qid] = probs_q
            epistemic_opt[qid] = var_q
            epistemic_tot[qid] = sum(var_q.values())
            if evidences[qid]:
                evidence_out[qid] = evidences[qid][0]

        self.last_epistemic_variance = epistemic_tot
        self.last_option_epistemic_variance = epistemic_opt
        self.last_evidence = evidence_out
        return out_probs


class _CancelTokenView:
    """Read-only cancellation token combining caller event and local speculative abort."""

    def __init__(
        self,
        caller_event: Any = None,
        local_abort_event: threading.Event | None = None,
    ) -> None:
        self._caller_event = caller_event
        self._local_abort_event = local_abort_event

    def is_set(self) -> bool:
        """Return True if either the caller event or local speculative abort is set."""
        if self._caller_event is not None and bool(self._caller_event.is_set()):
            return True
        if self._local_abort_event is not None and self._local_abort_event.is_set():
            return True
        return False


class CascadeDecisionOrchestrator:
    """Level-4 Total-Contract Multimodal Decision Funnel Orchestrator."""

    def __init__(
        self,
        stage1_backend: DecisionBackend,
        stage2_backend: DecisionBackend | None = None,
        hesitation_threshold: float = DEFAULT_HESITATION_THRESHOLD,
        prior_weight: float = 0.0,
        prior_gate_mode: str = "hesitant",
        temperature: float = 1.0,
        shortlist_top_k: int = 0,
        shortlist_pairwise_diff: bool = False,
        evidence_prompt: str = "",
        evidence_criteria: Mapping[str, str] | None = None,
        enable_stage2a_fast_exit: bool = False,
        escalate_on_inferred_evidence: bool = False,
        total_contract_mode: bool = True,
        sla_timeout_sec: float = 180.0,
        response_cache: ContentAddressedDecisionCache | None = None,
        oos_keys: Collection[str] = _DEFAULT_OOS_KEYS,
        conformal_q_hat: float | Mapping[str, float] | None = None,
        conformal_method: str = "raps",
        conformal_lam_reg: float = 0.01,
        conformal_k_reg: int = 1,
        escalate_on_conformal_ambiguous: bool = True,
        layer5_slot_context: Mapping[str, Mapping[str, Any]] | None = None,
        conformal_randomized: bool = False,
        conformal_seed: int | None = None,
        conformal_rng: random.Random | None = None,
        domain_competence: DomainCompetenceProfile | None = None,
        use_dawid_skene_poe_weights: bool = False,
        speculative_stage2: bool = False,
        stage2_prune_top_k: int = 0,
        voi_error_cost: float | None = None,
        voi_stage2_expected_accuracy: float = 0.95,
        voi_stage2_rpc_cost_usd: float = 0.005,
        voi_latency_cost_usd: float = 0.0,
        negative_transfer_margin: float = 0.05,
        negative_transfer_min_delta_hurt: int = -2,
        negative_transfer_brier_ratio: float = 2.5,
    ) -> None:
        self.stage1_backend = stage1_backend
        self.stage2_backend = stage2_backend
        self.hesitation_threshold = hesitation_threshold
        self.prior_weight = prior_weight
        self.prior_gate_mode = prior_gate_mode
        self.temperature = temperature
        self.shortlist_top_k = shortlist_top_k
        self.shortlist_pairwise_diff = shortlist_pairwise_diff
        self.evidence_prompt = evidence_prompt
        self.evidence_criteria: dict[str, str] | Any = (
            {str(k): str(v) for k, v in evidence_criteria.items()}
            if isinstance(evidence_criteria, Mapping)
            else evidence_criteria
        )
        self.enable_stage2a_fast_exit = enable_stage2a_fast_exit
        self.escalate_on_inferred_evidence = escalate_on_inferred_evidence
        self.total_contract_mode = total_contract_mode
        self.sla_timeout_sec = sla_timeout_sec
        self.response_cache = response_cache
        self.oos_keys: frozenset[str] | Any = (
            frozenset(str(k) for k in oos_keys)
            if isinstance(oos_keys, Collection) and not isinstance(oos_keys, (str, bytes, bytearray))
            else oos_keys
        )
        self.conformal_q_hat: float | dict[str, float] | Any = (
            dict(conformal_q_hat) if isinstance(conformal_q_hat, Mapping) else conformal_q_hat
        )
        self.conformal_method = conformal_method
        self.conformal_lam_reg = conformal_lam_reg
        self.conformal_k_reg = conformal_k_reg
        self.escalate_on_conformal_ambiguous = escalate_on_conformal_ambiguous
        self.conformal_randomized = conformal_randomized
        self.conformal_seed = conformal_seed
        self.conformal_rng = conformal_rng
        self.domain_competence = domain_competence
        self.use_dawid_skene_poe_weights = use_dawid_skene_poe_weights
        self.speculative_stage2 = speculative_stage2
        self.stage2_prune_top_k = stage2_prune_top_k
        self.voi_error_cost = voi_error_cost
        self.voi_stage2_expected_accuracy = voi_stage2_expected_accuracy
        self.voi_stage2_rpc_cost_usd = voi_stage2_rpc_cost_usd
        self.voi_latency_cost_usd = voi_latency_cost_usd
        self.negative_transfer_margin = negative_transfer_margin
        self.negative_transfer_min_delta_hurt = negative_transfer_min_delta_hurt
        self.negative_transfer_brier_ratio = negative_transfer_brier_ratio
        self.layer5_slot_context: dict[str, dict[str, Any]] | Any = (
            {
                str(qid): (dict(ctx) if isinstance(ctx, Mapping) else ctx)
                for qid, ctx in layer5_slot_context.items()
            }
            if isinstance(layer5_slot_context, Mapping)
            else layer5_slot_context
        )
        validated = self._validate_orchestrator_config(questions=None, check_init_backends=True)
        self.hesitation_threshold = validated["hesitation_threshold"]
        self.prior_weight = validated["prior_weight"]
        self.temperature = validated["temperature"]
        self.shortlist_top_k = validated["shortlist_top_k"]
        self.sla_timeout_sec = validated["sla_timeout_sec"]
        self.conformal_q_hat = validated["conformal_q_hat"]
        self.conformal_lam_reg = validated["conformal_lam_reg"]
        self.conformal_k_reg = validated["conformal_k_reg"]
        self.conformal_seed = validated["conformal_seed"]
        self.stage2_prune_top_k = validated["stage2_prune_top_k"]
        self.voi_error_cost = validated["voi_error_cost"]
        self.voi_stage2_expected_accuracy = validated["voi_stage2_expected_accuracy"]
        self.voi_stage2_rpc_cost_usd = validated["voi_stage2_rpc_cost_usd"]
        self.voi_latency_cost_usd = validated["voi_latency_cost_usd"]
        self.negative_transfer_margin = validated["negative_transfer_margin"]
        self.negative_transfer_min_delta_hurt = validated["negative_transfer_min_delta_hurt"]
        self.negative_transfer_brier_ratio = validated["negative_transfer_brier_ratio"]

    def _validate_orchestrator_config(
        self,
        *,
        questions: Mapping[str, DecisionQuestion] | None,
        check_init_backends: bool = False,
    ) -> dict[str, Any]:
        """Validate all orchestrator configuration fields in one shared pass."""
        if check_init_backends:
            if self.stage1_backend is None or not callable(
                getattr(self.stage1_backend, "score_questions", None)
            ):
                raise SchemaContractViolationError(
                    "stage1_backend must implement score_questions(state, questions, images)"
                )
            if self.stage2_backend is not None and not callable(
                getattr(self.stage2_backend, "score_questions", None)
            ):
                raise SchemaContractViolationError(
                    "stage2_backend must implement score_questions(state, questions, images) when provided"
                )
        for flag_name, flag_val in (
            ("shortlist_pairwise_diff", self.shortlist_pairwise_diff),
            ("enable_stage2a_fast_exit", self.enable_stage2a_fast_exit),
            ("escalate_on_inferred_evidence", self.escalate_on_inferred_evidence),
            ("total_contract_mode", self.total_contract_mode),
            ("escalate_on_conformal_ambiguous", self.escalate_on_conformal_ambiguous),
            ("conformal_randomized", self.conformal_randomized),
            ("use_dawid_skene_poe_weights", self.use_dawid_skene_poe_weights),
            ("speculative_stage2", self.speculative_stage2),
        ):
            if not isinstance(flag_val, bool):
                raise SchemaContractViolationError(
                    f"{flag_name} must be bool, got {flag_val!r}"
                )
        clean_hes = _require_nonneg_finite_number(self.hesitation_threshold, "hesitation_threshold")
        clean_pw = _require_nonneg_finite_number(self.prior_weight, "prior_weight")
        clean_temp = _require_positive_finite_number(self.temperature, "temperature")
        if not (MIN_TEMPERATURE <= clean_temp <= MAX_TEMPERATURE):
            raise SchemaContractViolationError(
                f"temperature must lie in [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}], got {self.temperature!r}"
            )
        clean_top_k = _require_nonneg_int(self.shortlist_top_k, "shortlist_top_k")
        clean_sla = _require_positive_finite_number(self.sla_timeout_sec, "sla_timeout_sec")
        if not isinstance(self.oos_keys, frozenset):
            raise SchemaContractViolationError("oos_keys must be a collection of strings")
        if not isinstance(self.prior_gate_mode, str) or self.prior_gate_mode not in VALID_PRIOR_GATE_MODES:
            raise SchemaContractViolationError(
                f"prior_gate_mode must be one of {VALID_PRIOR_GATE_MODES}, got {self.prior_gate_mode!r}"
            )
        if not isinstance(self.evidence_prompt, str):
            raise SchemaContractViolationError(
                f"evidence_prompt must be str, got {self.evidence_prompt!r}"
            )
        if self.evidence_criteria is not None and not isinstance(self.evidence_criteria, Mapping):
            raise SchemaContractViolationError("evidence_criteria must be a mapping when provided")
        clean_q_hat = self._validated_conformal_q_hat()
        clean_lam = _require_nonneg_finite_number(self.conformal_lam_reg, "conformal_lam_reg")
        clean_k = _require_nonneg_int(self.conformal_k_reg, "conformal_k_reg")
        clean_seed = (
            _require_strict_int(self.conformal_seed, "conformal_seed")
            if self.conformal_seed is not None
            else None
        )
        if self.domain_competence is not None and not isinstance(
            self.domain_competence, DomainCompetenceProfile
        ):
            raise SchemaContractViolationError(
                f"domain_competence must be a DomainCompetenceProfile or None, got {self.domain_competence!r}"
            )
        if self.use_dawid_skene_poe_weights and self.domain_competence is None:
            has_all_slot_profiles = (
                questions is not None
                and isinstance(questions, Mapping)
                and bool(questions)
                and all(
                    isinstance(q_obj, DecisionQuestion)
                    and isinstance(q_obj.domain_competence, DomainCompetenceProfile)
                    for q_obj in questions.values()
                )
            )
            if not has_all_slot_profiles:
                raise SchemaContractViolationError(
                    "use_dawid_skene_poe_weights=True requires domain_competence to be set"
                )
        clean_stage2_prune = _require_nonneg_int(self.stage2_prune_top_k, "stage2_prune_top_k")
        if clean_stage2_prune == 1:
            raise SchemaContractViolationError("stage2_prune_top_k must be 0 or >= 2")
        clean_voi_acc = self._validate_unit_interval_number(
            self.voi_stage2_expected_accuracy, "voi_stage2_expected_accuracy"
        )
        clean_voi_err = (
            _require_nonneg_finite_number(self.voi_error_cost, "voi_error_cost")
            if self.voi_error_cost is not None
            else None
        )
        clean_voi_rpc = _require_nonneg_finite_number(
            self.voi_stage2_rpc_cost_usd, "voi_stage2_rpc_cost_usd"
        )
        clean_voi_lat = _require_nonneg_finite_number(
            self.voi_latency_cost_usd, "voi_latency_cost_usd"
        )
        clean_nt_margin = _require_nonneg_finite_number(
            self.negative_transfer_margin, "negative_transfer_margin"
        )
        clean_nt_min_hurt = _require_strict_int(
            self.negative_transfer_min_delta_hurt, "negative_transfer_min_delta_hurt"
        )
        if clean_nt_min_hurt > 0:
            raise SchemaContractViolationError("negative_transfer_min_delta_hurt must be <= 0")
        clean_nt_brier = _require_finite_number(
            self.negative_transfer_brier_ratio, "negative_transfer_brier_ratio"
        )
        if clean_nt_brier <= 1.0:
            raise SchemaContractViolationError("negative_transfer_brier_ratio must be > 1.0")
        return {
            "hesitation_threshold": clean_hes,
            "prior_weight": clean_pw,
            "temperature": clean_temp,
            "shortlist_top_k": clean_top_k,
            "sla_timeout_sec": clean_sla,
            "conformal_q_hat": clean_q_hat,
            "conformal_lam_reg": clean_lam,
            "conformal_k_reg": clean_k,
            "conformal_seed": clean_seed,
            "stage2_prune_top_k": clean_stage2_prune,
            "voi_error_cost": clean_voi_err,
            "voi_stage2_expected_accuracy": clean_voi_acc,
            "voi_stage2_rpc_cost_usd": clean_voi_rpc,
            "voi_latency_cost_usd": clean_voi_lat,
            "negative_transfer_margin": clean_nt_margin,
            "negative_transfer_min_delta_hurt": clean_nt_min_hurt,
            "negative_transfer_brier_ratio": clean_nt_brier,
        }

    @staticmethod
    def _validate_unit_interval_number(raw_value: Any, field: str) -> float:
        value = _require_finite_number(raw_value, field)
        if value < 0.0 or value > 1.0:
            raise SchemaContractViolationError(
                f"{field} must lie in [0.0, 1.0], got {raw_value!r}"
            )
        return 0.0 if value == 0.0 else value

    def _slot_competence_profile(
        self,
        qid: str,
        questions: Mapping[str, DecisionQuestion],
    ) -> DomainCompetenceProfile | None:
        if qid in questions and questions[qid].domain_competence is not None:
            slot_comp = questions[qid].domain_competence
            if not isinstance(slot_comp, DomainCompetenceProfile):
                raise SchemaContractViolationError(
                    f"questions[{qid!r}].domain_competence must be a DomainCompetenceProfile or None"
                )
            return slot_comp
        return self.domain_competence

    def _is_slot_negative_transfer(self, profile: DomainCompetenceProfile | None) -> bool:
        if profile is None:
            return False
        try:
            return profile.is_negative_transfer(
                margin=self.negative_transfer_margin,
                min_delta_hurt=self.negative_transfer_min_delta_hurt,
                brier_degradation_ratio=self.negative_transfer_brier_ratio,
            )
        except ValueError as exc:
            raise SchemaContractViolationError(str(exc)) from exc

    @staticmethod
    def _invoke_backend_score_questions(
        backend: DecisionBackend,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None,
        cancel_token: _CancelTokenView | None,
    ) -> Mapping[str, Mapping[str, float]]:
        if cancel_token is not None and cancel_token.is_set():
            raise cf.CancelledError("Decision evaluation cancelled via cancel_event")
        score_fn = backend.score_questions
        accepts_cancel = False
        try:
            score_sig = inspect.signature(score_fn)
            accepts_cancel = "cancel_event" in score_sig.parameters
        except (TypeError, ValueError):
            accepts_cancel = False
        if accepts_cancel:
            result = score_fn(state, questions, images, cancel_event=cancel_token)  # type: ignore[call-arg]
        else:
            result = score_fn(state, questions, images)
        if cancel_token is not None and cancel_token.is_set():
            raise cf.CancelledError("Decision evaluation cancelled via cancel_event")
        return result

    @staticmethod
    def _validate_conformal_q_hat_value(raw_q: Any, field: str) -> float:
        if isinstance(raw_q, bool) or not isinstance(raw_q, (int, float)):
            raise SchemaContractViolationError(
                f"{field} must be a non-boolean number >= 0, got {raw_q!r}"
            )
        val = float(raw_q)
        if math.isnan(val) or val < 0.0:
            raise SchemaContractViolationError(f"{field} must be >= 0 and not NaN, got {raw_q!r}")
        return 0.0 if val == 0.0 else val

    def _validated_conformal_q_hat(self) -> float | dict[str, float] | None:
        if self.conformal_q_hat is None:
            return None
        if isinstance(self.conformal_q_hat, Mapping):
            out: dict[str, float] = {}
            for raw_k, raw_v in self.conformal_q_hat.items():
                if not isinstance(raw_k, str) or not raw_k:
                    raise SchemaContractViolationError(
                        "conformal_q_hat mapping keys must be non-empty strings"
                    )
                out[raw_k] = self._validate_conformal_q_hat_value(
                    raw_v, f"conformal_q_hat[{raw_k!r}]"
                )
            return out
        return self._validate_conformal_q_hat_value(self.conformal_q_hat, "conformal_q_hat")

    def _resolve_slot_q_hat(
        self,
        qid: str,
        validated_q_hat: float | Mapping[str, float] | None = None,
    ) -> float | None:
        clean_q = (
            validated_q_hat
            if validated_q_hat is not None
            else self._validated_conformal_q_hat()
        )
        if clean_q is None:
            return None
        if isinstance(clean_q, Mapping):
            return clean_q.get(qid)
        return clean_q

    @staticmethod
    def _validate_nested_float_map(
        raw: Mapping[str, Mapping[str, float]] | None,
        field: str,
    ) -> dict[str, dict[str, float]] | None:
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise SchemaContractViolationError(f"{field} must be a mapping")
        out: dict[str, dict[str, float]] = {}
        for qid, inner in raw.items():
            if not isinstance(qid, str) or not qid:
                raise SchemaContractViolationError(f"{field} slot keys must be non-empty strings")
            if not isinstance(inner, Mapping):
                raise SchemaContractViolationError(f"{field}[{qid!r}] must be a mapping")
            slot_out: dict[str, float] = {}
            for opt_k, opt_v in inner.items():
                if not isinstance(opt_k, str) or not opt_k:
                    raise SchemaContractViolationError(
                        f"{field}[{qid!r}] option keys must be non-empty strings"
                    )
                slot_out[opt_k] = _require_finite_number(opt_v, f"{field}[{qid!r}][{opt_k!r}]")
            out[qid] = slot_out
        return out

    @staticmethod
    def _validate_pack_map(
        raw: Mapping[str, int] | None,
        field: str,
    ) -> dict[str, int] | None:
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise SchemaContractViolationError(f"{field} must be a mapping")
        out: dict[str, int] = {}
        for k, v in raw.items():
            if not isinstance(k, str) or not k:
                raise SchemaContractViolationError(f"{field} keys must be non-empty strings")
            out[k] = _require_strict_int(v, f"{field}[{k!r}]")
        return out

    @staticmethod
    def _validate_flat_float_map(
        raw: Mapping[str, float] | None,
        field: str,
    ) -> dict[str, float] | None:
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise SchemaContractViolationError(f"{field} must be a mapping")
        out: dict[str, float] = {}
        for k, v in raw.items():
            if not isinstance(k, str) or not k:
                raise SchemaContractViolationError(f"{field} keys must be non-empty strings")
            out[k] = _require_finite_number(v, f"{field}[{k!r}]")
        return out

    @classmethod
    def _validate_slot_context_map(
        cls,
        raw: Mapping[str, Mapping[str, Any]] | None,
        field: str,
    ) -> dict[str, dict[str, Any]] | None:
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise SchemaContractViolationError(f"{field} must be a mapping")
        out: dict[str, dict[str, Any]] = {}
        for qid, ctx in raw.items():
            if not isinstance(qid, str) or not qid:
                raise SchemaContractViolationError(f"{field} slot keys must be non-empty strings")
            if not isinstance(ctx, Mapping):
                raise SchemaContractViolationError(f"{field}[{qid!r}] must be a mapping")
            clean_ctx: dict[str, Any] = dict(ctx)
            if "candidate_pack_sizes" in ctx and ctx["candidate_pack_sizes"] is not None:
                clean_ctx["candidate_pack_sizes"] = cls._validate_pack_map(
                    ctx["candidate_pack_sizes"], f"{field}[{qid!r}].candidate_pack_sizes"
                )
            if "decoded_pack_size" in ctx and ctx["decoded_pack_size"] is not None:
                clean_ctx["decoded_pack_size"] = _require_strict_int(
                    ctx["decoded_pack_size"], f"{field}[{qid!r}].decoded_pack_size"
                )
            if "visual_energies" in ctx and ctx["visual_energies"] is not None:
                clean_ctx["visual_energies"] = cls._validate_flat_float_map(
                    ctx["visual_energies"], f"{field}[{qid!r}].visual_energies"
                )
            if "rank1_id" in ctx and ctx["rank1_id"] is not None:
                if not isinstance(ctx["rank1_id"], str):
                    raise SchemaContractViolationError(
                        f"{field}[{qid!r}].rank1_id must be a string"
                    )
                clean_ctx["rank1_id"] = ctx["rank1_id"]
            if "rank1_visual_similarity" in ctx and ctx["rank1_visual_similarity"] is not None:
                clean_ctx["rank1_visual_similarity"] = _require_finite_number(
                    ctx["rank1_visual_similarity"], f"{field}[{qid!r}].rank1_visual_similarity"
                )
            out[qid] = clean_ctx
        return out

    def _resolve_slot_layer5_args(
        self,
        qid: str,
        *,
        slot_context_override: Mapping[str, Mapping[str, Any]] | None,
        candidate_pack_sizes: Mapping[str, int] | None,
        decoded_pack_size: int | None,
        visual_energies: Mapping[str, float] | None,
        rank1_id: str | None,
        rank1_visual_similarity: float | None,
    ) -> tuple[
        Mapping[str, int] | None,
        int | None,
        Mapping[str, float] | None,
        str | None,
        float | None,
    ]:
        ctx: Mapping[str, Any] = {}
        if slot_context_override is not None and qid in slot_context_override:
            ctx = slot_context_override[qid]
        elif isinstance(self.layer5_slot_context, Mapping) and qid in self.layer5_slot_context:
            ctx = self.layer5_slot_context[qid]
        if not ctx:
            return (
                candidate_pack_sizes,
                decoded_pack_size,
                visual_energies,
                rank1_id,
                rank1_visual_similarity,
            )
        c_packs = ctx.get("candidate_pack_sizes", candidate_pack_sizes)
        d_pack = ctx.get("decoded_pack_size", decoded_pack_size)
        v_en = ctx.get("visual_energies", visual_energies)
        r1_id = ctx.get("rank1_id", rank1_id)
        r1_sim = ctx.get("rank1_visual_similarity", rank1_visual_similarity)
        if r1_id is not None and not isinstance(r1_id, str):
            raise SchemaContractViolationError(f"layer5_slot_context[{qid!r}].rank1_id must be str")
        return (
            self._validate_pack_map(c_packs, f"layer5_slot_context[{qid!r}].candidate_pack_sizes"),
            _require_strict_int(d_pack, f"layer5_slot_context[{qid!r}].decoded_pack_size")
            if d_pack is not None
            else None,
            self._validate_flat_float_map(v_en, f"layer5_slot_context[{qid!r}].visual_energies"),
            r1_id,
            _require_finite_number(r1_sim, f"layer5_slot_context[{qid!r}].rank1_visual_similarity")
            if r1_sim is not None
            else None,
        )

    def _quarantine_result(
        self,
        questions: Mapping[str, DecisionQuestion],
        exc: DecisionContractError,
        t0: float,
        cache_key: str,
    ) -> DecisionResult:
        term = (
            DecisionTerminalState.RETRY_PENDING
            if exc.retryable
            else DecisionTerminalState.REJECTED_CONTRACT_VIOLATION
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        safe_qids = (
            [str(qid) for qid in questions.keys()] if isinstance(questions, Mapping) else []
        )
        slots_err = {
            qid: SlotReadout(
                slot_id=qid,
                predicted="",
                probabilities={},
                raw_probabilities={},
                h_raw=1.0,
                confidence=0.0,
                escalated=False,
                guard_applied="contract_quarantine",
                backend_name=self.stage1_backend.name,
                passes_used=0,
                terminal_state=term,
                failure_category=exc.failure_category,
            )
            for qid in safe_qids
        }
        return DecisionResult(
            slots=slots_err,
            escalated=False,
            escalation_reasons=[f"quarantine:{exc.failure_category.value}:{exc}"],
            latency_ms=elapsed_ms,
            backend_name=self.stage1_backend.name,
            raw_metadata={"error": str(exc), "status_code": exc.status_code},
            terminal_state=term,
            failure_category=exc.failure_category,
            cache_hit=False,
            cache_key=cache_key,
        )

    def evaluate(
        self,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None = None,
        prior_logits: Mapping[str, Mapping[str, float]] | None = None,
        shortlist_scores: Mapping[str, Mapping[str, float]] | None = None,
        candidate_pack_sizes: Mapping[str, int] | None = None,
        decoded_pack_size: int | None = None,
        visual_energies: Mapping[str, float] | None = None,
        rank1_id: str | None = None,
        rank1_visual_similarity: float | None = None,
        sister_pack_collision: bool = False,
        layer5_slot_context: Mapping[str, Mapping[str, Any]] | None = None,
        tenant_id: str = "default",
        cancel_event: threading.Event | None = None,
    ) -> DecisionResult:
        t0 = time.perf_counter()
        cache_key = ""
        try:
            if cancel_event is not None and not callable(getattr(cancel_event, "is_set", None)):
                raise SchemaContractViolationError(
                    "cancel_event must provide a callable is_set() method when provided"
                )
            if cancel_event is not None and bool(cancel_event.is_set()):
                raise cf.CancelledError("Decision evaluation cancelled before Stage 1")
            validated = self._validate_orchestrator_config(questions=questions)
            clean_hes = validated["hesitation_threshold"]
            clean_pw = validated["prior_weight"]
            clean_temp = validated["temperature"]
            clean_top_k = validated["shortlist_top_k"]
            clean_q_hat = validated["conformal_q_hat"]
            clean_stage2_prune = validated["stage2_prune_top_k"]
            clean_voi_acc = validated["voi_stage2_expected_accuracy"]
            clean_voi_err = validated["voi_error_cost"]
            clean_voi_rpc = validated["voi_stage2_rpc_cost_usd"]
            clean_voi_lat = validated["voi_latency_cost_usd"]
            clean_nt_margin = validated["negative_transfer_margin"]
            clean_nt_min_hurt = validated["negative_transfer_min_delta_hurt"]
            clean_nt_brier = validated["negative_transfer_brier_ratio"]
            if not isinstance(sister_pack_collision, bool):
                raise SchemaContractViolationError(
                    f"sister_pack_collision must be bool, got {sister_pack_collision!r}"
                )
            clean_dec_pack = (
                _require_strict_int(decoded_pack_size, "decoded_pack_size")
                if decoded_pack_size is not None
                else None
            )
            if rank1_id is not None and not isinstance(rank1_id, str):
                raise SchemaContractViolationError(
                    f"rank1_id must be a string when provided, got {rank1_id!r}"
                )
            clean_r1_sim = (
                _require_finite_number(rank1_visual_similarity, "rank1_visual_similarity")
                if rank1_visual_similarity is not None
                else None
            )
            clean_prior_logits = self._validate_nested_float_map(prior_logits, "prior_logits")
            clean_shortlist_scores = self._validate_nested_float_map(
                shortlist_scores, "shortlist_scores"
            )
            clean_pack_sizes = self._validate_pack_map(candidate_pack_sizes, "candidate_pack_sizes")
            clean_visual_energies = self._validate_flat_float_map(visual_energies, "visual_energies")
            clean_init_slot_ctx = self._validate_slot_context_map(
                self.layer5_slot_context, "layer5_slot_context"
            )
            clean_call_slot_ctx = self._validate_slot_context_map(
                layer5_slot_context, "call_layer5_slot_context"
            )
            if isinstance(questions, Mapping):
                for q_slot_id, q_slot_obj in questions.items():
                    if isinstance(q_slot_obj, DecisionQuestion) and q_slot_obj.domain_competence is not None:
                        if not isinstance(q_slot_obj.domain_competence, DomainCompetenceProfile):
                            raise SchemaContractViolationError(
                                f"questions[{q_slot_id!r}].domain_competence must be a DomainCompetenceProfile or None"
                            )

            s1_name = getattr(self.stage1_backend, "name", None)
            if not isinstance(s1_name, str) or not s1_name.strip():
                raise SchemaContractViolationError("stage1_backend.name must be a non-empty string")
            if self.stage2_backend is not None:
                s2_raw_name = getattr(self.stage2_backend, "name", None)
                if not isinstance(s2_raw_name, str) or not s2_raw_name.strip():
                    raise SchemaContractViolationError("stage2_backend.name must be a non-empty string")
                s2_name = s2_raw_name
            else:
                s2_name = "none"
            extra_cfg: dict[str, Any] = {
                "hesitation_threshold": clean_hes,
                "prior_weight": clean_pw,
                "prior_gate_mode": self.prior_gate_mode,
                "temperature": clean_temp,
                "shortlist_top_k": clean_top_k,
                "shortlist_pairwise_diff": self.shortlist_pairwise_diff,
                "evidence_prompt": self.evidence_prompt,
                "enable_stage2a_fast_exit": self.enable_stage2a_fast_exit,
                "sister_pack_collision": sister_pack_collision,
                "decoded_pack_size": clean_dec_pack,
            }
            if (
                (self.stage2_backend is not None and s2_name == "none")
                or "->" in s1_name
                or (self.stage2_backend is not None and "->" in s2_name)
            ):
                extra_cfg["backend_pair"] = [
                    s1_name,
                    s2_name if self.stage2_backend is not None else None,
                ]
            if self.oos_keys != _DEFAULT_OOS_KEYS:
                extra_cfg["oos_keys"] = sorted(self.oos_keys)
            if self.evidence_criteria is not None:
                extra_cfg["evidence_criteria"] = dict(self.evidence_criteria)
            if self.escalate_on_inferred_evidence:
                extra_cfg["escalate_on_inferred_evidence"] = True
            if clean_init_slot_ctx is not None and clean_call_slot_ctx is None:
                extra_cfg["layer5_slot_context"] = clean_init_slot_ctx
            elif clean_init_slot_ctx is None and clean_call_slot_ctx is not None:
                extra_cfg["call_layer5_slot_context"] = clean_call_slot_ctx
            elif clean_init_slot_ctx is not None and clean_call_slot_ctx is not None:
                extra_cfg["layer5_slot_context"] = clean_init_slot_ctx
                extra_cfg["call_layer5_slot_context"] = clean_call_slot_ctx

            if clean_prior_logits is not None:
                extra_cfg["prior_logits"] = clean_prior_logits
            if clean_shortlist_scores is not None:
                extra_cfg["shortlist_scores"] = clean_shortlist_scores
            if clean_pack_sizes is not None:
                extra_cfg["candidate_pack_sizes"] = clean_pack_sizes
            if clean_visual_energies is not None:
                extra_cfg["visual_energies"] = clean_visual_energies
            if rank1_id is not None:
                extra_cfg["rank1_id"] = rank1_id
            if clean_r1_sim is not None:
                extra_cfg["rank1_visual_similarity"] = clean_r1_sim
            if self.domain_competence is not None:
                extra_cfg["domain_competence"] = {
                    "stage1_accuracy": self.domain_competence.stage1_accuracy,
                    "stage2_accuracy": self.domain_competence.stage2_accuracy,
                    "num_options": self.domain_competence.num_options,
                    "paired_escalation_delta": self.domain_competence.paired_escalation_delta,
                    "sample_count": self.domain_competence.sample_count,
                    "stage1_brier": self.domain_competence.stage1_brier,
                    "stage2_brier": self.domain_competence.stage2_brier,
                }
            if self.use_dawid_skene_poe_weights:
                extra_cfg["use_dawid_skene_poe_weights"] = True
            if self.speculative_stage2:
                extra_cfg["speculative_stage2"] = True
            if clean_stage2_prune > 0:
                extra_cfg["stage2_prune_top_k"] = clean_stage2_prune
            if clean_voi_err is not None:
                extra_cfg["voi_error_cost"] = clean_voi_err
                extra_cfg["voi_stage2_expected_accuracy"] = clean_voi_acc
                extra_cfg["voi_stage2_rpc_cost_usd"] = clean_voi_rpc
                extra_cfg["voi_latency_cost_usd"] = clean_voi_lat
            if (
                clean_nt_margin != 0.05
                or clean_nt_min_hurt != -2
                or clean_nt_brier != 2.5
            ):
                extra_cfg["negative_transfer_thresholds"] = {
                    "margin": clean_nt_margin,
                    "min_delta_hurt": clean_nt_min_hurt,
                    "brier_degradation_ratio": clean_nt_brier,
                }

            if clean_q_hat is not None:
                if not isinstance(self.conformal_method, str) or self.conformal_method not in (
                    "lac",
                    "aps",
                    "raps",
                ):
                    raise SchemaContractViolationError(
                        f"conformal_method must be 'lac', 'aps', or 'raps', got {self.conformal_method!r}"
                    )
                clean_lam = _require_nonneg_finite_number(self.conformal_lam_reg, "conformal_lam_reg")
                clean_k = _require_strict_int(self.conformal_k_reg, "conformal_k_reg")
                if clean_k < 0:
                    raise SchemaContractViolationError(
                        f"conformal_k_reg must be >= 0, got {self.conformal_k_reg!r}"
                    )
                extra_cfg["conformal_q_hat"] = clean_q_hat
                extra_cfg["conformal_method"] = self.conformal_method
                extra_cfg["conformal_lam_reg"] = clean_lam
                extra_cfg["conformal_k_reg"] = clean_k
                extra_cfg["escalate_on_conformal_ambiguous"] = bool(
                    self.escalate_on_conformal_ambiguous
                )
                if self.conformal_randomized or self.conformal_seed is not None:
                    extra_cfg["conformal_randomized"] = self.conformal_randomized
                    extra_cfg["conformal_seed"] = self.conformal_seed

            require_explicit_tenant = bool(
                self.response_cache is not None and self.response_cache.require_explicit_tenant
            )
            cache_key = compute_decision_cache_key(
                f"{s1_name}->{s2_name}",
                state,
                questions,
                images,
                extra_config=extra_cfg,
                tenant_id=tenant_id,
                require_explicit_tenant=require_explicit_tenant,
            )
            can_use_cache = self.response_cache is not None and not (
                clean_q_hat is not None and self.conformal_randomized
            )
            if can_use_cache and self.response_cache is not None:
                cached = self.response_cache.get(cache_key, tenant_id=tenant_id)
                if cached is not None:
                    cached.latency_ms = (time.perf_counter() - t0) * 1000.0
                    return cached

            return self._evaluate_inner(
                t0=t0,
                cache_key=cache_key,
                can_use_cache=can_use_cache,
                tenant_id=tenant_id,
                state=state,
                questions=questions,
                images=images,
                prior_logits=clean_prior_logits,
                shortlist_scores=clean_shortlist_scores,
                candidate_pack_sizes=clean_pack_sizes,
                decoded_pack_size=clean_dec_pack,
                visual_energies=clean_visual_energies,
                rank1_id=rank1_id,
                rank1_visual_similarity=clean_r1_sim,
                sister_pack_collision=sister_pack_collision,
                layer5_slot_context=clean_call_slot_ctx,
                cancel_event=cancel_event,
                validated_conformal_q_hat=clean_q_hat,
            )
        except DecisionContractError as exc:
            if not self.total_contract_mode:
                raise
            return self._quarantine_result(questions, exc, t0, cache_key)

    def _evaluate_inner(
        self,
        *,
        t0: float,
        cache_key: str,
        can_use_cache: bool = True,
        tenant_id: str = "default",
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        images: Sequence[str] | None,
        prior_logits: Mapping[str, Mapping[str, float]] | None,
        shortlist_scores: Mapping[str, Mapping[str, float]] | None,
        candidate_pack_sizes: Mapping[str, int] | None,
        decoded_pack_size: int | None,
        visual_energies: Mapping[str, float] | None,
        rank1_id: str | None,
        rank1_visual_similarity: float | None,
        sister_pack_collision: bool,
        layer5_slot_context: Mapping[str, Mapping[str, Any]] | None = None,
        cancel_event: threading.Event | None = None,
        validated_conformal_q_hat: float | Mapping[str, float] | None = None,
    ) -> DecisionResult:
        # 1. Stage 2A Adaptive Fast-Exit check for single-slot retrieval verification
        if self.enable_stage2a_fast_exit and len(questions) == 1 and prior_logits:
            only_qid = next(iter(questions.keys()))
            only_question = questions[only_qid]
            allowed_opts = only_question.option_keys()
            allowed_set = set(allowed_opts)
            slot_priors = prior_logits.get(only_qid, {})
            if slot_priors and allowed_opts:
                max_lp = max(slot_priors.values())
                exps = {k: math.exp(v - max_lp) for k, v in slot_priors.items()}
                tot = sum(exps.values())
                prior_probs = {k: v / tot for k, v in exps.items()}
                fast_ok, winner = stage2a_fast_exit_gate(
                    prior_probs,
                    sister_pack_collision=sister_pack_collision,
                )
                if fast_ok and winner is not None and winner in allowed_set:
                    closed_raw = {k: prior_probs.get(k, 0.0) for k in allowed_opts}
                    closed_tot = sum(closed_raw.values())
                    closed_probs = (
                        {k: v / closed_tot for k, v in closed_raw.items()}
                        if closed_tot > 0.0
                        else {k: 1.0 / len(allowed_opts) for k in allowed_opts}
                    )
                    h_fast = normalized_entropy(closed_probs)
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    term = (
                        DecisionTerminalState.ABSTAIN_OOS
                        if winner in self.oos_keys
                        else DecisionTerminalState.STAGE2A_FAST_EXIT
                    )
                    f_cat_fast = (
                        FailureCategory.ABSTAINED_OOS
                        if term == DecisionTerminalState.ABSTAIN_OOS
                        else FailureCategory.NONE
                    )
                    fast_exit_result = DecisionResult(
                        slots={
                            only_qid: SlotReadout(
                                slot_id=only_qid,
                                predicted=winner,
                                probabilities=closed_probs,
                                raw_probabilities=closed_probs,
                                h_raw=h_fast,
                                confidence=1.0 - h_fast,
                                escalated=False,
                                guard_applied="stage2a_fast_exit",
                                backend_name="stage2a_prior_fast_exit",
                                passes_used=0,
                                terminal_state=term,
                                failure_category=f_cat_fast,
                            )
                        },
                        escalated=False,
                        latency_ms=elapsed,
                        backend_name="stage2a_prior_fast_exit",
                        terminal_state=term,
                        failure_category=f_cat_fast,
                        cache_key=cache_key,
                    )
                    if can_use_cache and self.response_cache is not None:
                        self.response_cache.put(
                            cache_key, fast_exit_result, tenant_id=tenant_id
                        )
                    return fast_exit_result

        # 2. Optional Wide-Option Shortlist for questions exceeding Stage-1 native ceiling
        stage1_ceiling = int(getattr(self.stage1_backend, "max_native_options", MAX_OPTIONS_PER_SLOT))
        active_questions: dict[str, DecisionQuestion] = {}
        for qid, q in questions.items():
            if self.shortlist_top_k > 0 and len(q.option_keys()) > stage1_ceiling:
                s_map = (
                    (shortlist_scores or {}).get(qid)
                    or (prior_logits or {}).get(qid)
                    or q.prior_logits
                    or {}
                )
                if s_map:
                    try:
                        active_questions[qid] = shortlist_wide_question(
                            q,
                            s_map,
                            top_k=self.shortlist_top_k,
                            pairwise_diff=self.shortlist_pairwise_diff,
                            max_options_ceiling=stage1_ceiling,
                        )
                    except DecisionContractError:
                        raise
                    except (ValueError, TypeError) as exc:
                        raise SchemaContractViolationError(str(exc)) from exc
                else:
                    active_questions[qid] = q
            else:
                active_questions[qid] = q

        # 3. Optional Co-Denoised / Causal Evidence Slot Injection
        evidence_slot_id: str | None = None
        if self.evidence_prompt.strip():
            try:
                active_questions = inject_evidence_slot(
                    active_questions,
                    self.evidence_prompt,
                    self.evidence_criteria,
                )
            except DecisionContractError:
                raise
            except (ValueError, TypeError) as exc:
                raise SchemaContractViolationError(str(exc)) from exc
            evidence_slot_id = "evidence_feature"

        local_stage2_abort = threading.Event()
        stage1_cancel_token = _CancelTokenView(cancel_event)
        stage2_cancel_token = _CancelTokenView(cancel_event, local_stage2_abort)
        speculative_executor: cf.ThreadPoolExecutor | None = None
        speculative_future: cf.Future[Mapping[str, Mapping[str, float]]] | None = None
        speculative_qids: frozenset[str] = frozenset()

        try:
            # 3.5. Optional t=0 Speculative Stage-2 Launch (skipped when all questions are
            # choice questions whose DomainCompetenceProfile trips is_negative_transfer)
            if self.speculative_stage2 and self.stage2_backend is not None:
                non_ev_qids = [qid for qid in active_questions if qid != evidence_slot_id]
                all_choice_negative_transfer = bool(non_ev_qids) and all(
                    active_questions[qid].type == "choice"
                    and self._is_slot_negative_transfer(self._slot_competence_profile(qid, questions))
                    for qid in non_ev_qids
                )
                if not all_choice_negative_transfer:
                    spec_questions = {
                        qid: active_questions[qid]
                        for qid in non_ev_qids
                        if not (
                            active_questions[qid].type == "choice"
                            and self._is_slot_negative_transfer(
                                self._slot_competence_profile(qid, questions)
                            )
                        )
                    }
                    if spec_questions:
                        speculative_qids = frozenset(spec_questions.keys())
                        speculative_executor = cf.ThreadPoolExecutor(max_workers=1)
                        speculative_future = speculative_executor.submit(
                            self._invoke_backend_score_questions,
                            self.stage2_backend,
                            state,
                            spec_questions,
                            images,
                            stage2_cancel_token,
                        )

            # 4. Run Stage-1 Fast Backend with SLA and cancellation checks
            raw_stage1 = self._invoke_backend_score_questions(
                self.stage1_backend,
                state,
                active_questions,
                images,
                stage1_cancel_token,
            )
            if (time.perf_counter() - t0) > self.sla_timeout_sec:
                raise UpstreamTransientError(
                    f"Stage-1 exceeded SLA budget ({self.sla_timeout_sec:.1f}s)"
                )
            if not isinstance(raw_stage1, Mapping):
                raise SchemaContractViolationError("Stage-1 backend returned non-mapping response")
            backend_evidence: Mapping[str, str] = (
                getattr(self.stage1_backend, "last_evidence", {}) or {}
            )
            stage1_epistemic: Mapping[str, float] = (
                getattr(self.stage1_backend, "last_epistemic_variance", {}) or {}
            )

            injected_ev_choice = ""
            if evidence_slot_id and evidence_slot_id in raw_stage1 and raw_stage1[evidence_slot_id]:
                ev_dist = _validate_slot_distribution(
                    raw_stage1[evidence_slot_id], f"Stage-1 slot {evidence_slot_id!r}"
                )
                injected_ev_choice = max(ev_dist.items(), key=lambda kv: kv[1])[0]

            slots_out: dict[str, SlotReadout] = {}
            escalated_qids: list[str] = []
            escalation_reasons: list[str] = []
            slot_stage1_uniform: dict[str, bool] = {}

            for qid, q in active_questions.items():
                raw_dist = _validate_slot_distribution(raw_stage1.get(qid), f"Stage-1 slot {qid!r}")
                slot_stage1_uniform[qid] = is_uniform_distribution(raw_dist)

                # Evaluate Split Conformal / RAPS set strictly on raw_dist BEFORE Stage-1 prior fusion.
                slot_conformal_set: list[str] = []
                conformal_esc = False
                slot_q_hat = (
                    self._resolve_slot_q_hat(qid, validated_q_hat=validated_conformal_q_hat)
                    if qid != evidence_slot_id
                    else None
                )
                if slot_q_hat is not None:
                    try:
                        conf_res = conformal_prediction_set(
                            raw_dist,
                            slot_q_hat,
                            method=self.conformal_method,
                            lam_reg=self.conformal_lam_reg,
                            k_reg=self.conformal_k_reg,
                            abstain_keys=self.oos_keys,
                            randomized=self.conformal_randomized,
                            seed=self.conformal_seed,
                            rng=self.conformal_rng,
                        )
                    except DecisionContractError:
                        raise
                    except (ValueError, TypeError) as exc:
                        raise SchemaContractViolationError(str(exc)) from exc
                    slot_conformal_set = conf_res.prediction_set
                    if self.escalate_on_conformal_ambiguous:
                        conformal_esc = conf_res.should_escalate

                slot_prior = (
                    ((prior_logits or {}).get(qid) or q.prior_logits or None)
                    if qid != evidence_slot_id
                    else None
                )
                try:
                    fused_dist, h_raw, should_esc = pre_gated_bayesian_poe_fusion(
                        raw_dist,
                        prior_logits=slot_prior,
                        prior_weight=self.prior_weight if slot_prior else 0.0,
                        temperature=self.temperature,
                        hesitation_threshold=self.hesitation_threshold,
                        gate_mode=self.prior_gate_mode,
                    )
                except DecisionContractError:
                    raise
                except (ValueError, TypeError) as exc:
                    raise SchemaContractViolationError(str(exc)) from exc
                predicted = max(fused_dist.items(), key=lambda kv: kv[1])[0]
                guard_name = "none"
                if qid != evidence_slot_id:
                    s1_packs, s1_dec_pack, s1_ven, s1_r1_id, s1_r1_sim = self._resolve_slot_layer5_args(
                        qid,
                        slot_context_override=layer5_slot_context,
                        candidate_pack_sizes=candidate_pack_sizes,
                        decoded_pack_size=decoded_pack_size,
                        visual_energies=visual_energies,
                        rank1_id=rank1_id,
                        rank1_visual_similarity=rank1_visual_similarity,
                    )
                    slot_allowed_s1 = set(q.option_keys())
                    if s1_packs:
                        s1_packs = {k: v for k, v in s1_packs.items() if k in slot_allowed_s1} or None
                    if s1_r1_id is not None and s1_r1_id not in slot_allowed_s1:
                        s1_r1_id = None
                    if s1_packs or s1_ven or s1_r1_sim is not None:
                        try:
                            predicted, guard_name = apply_layer5_deterministic_guards(
                                chosen_id=predicted,
                                raw_probs=raw_dist,
                                candidate_pack_sizes=s1_packs,
                                decoded_pack_size=s1_dec_pack,
                                visual_energies=s1_ven,
                                rank1_id=s1_r1_id,
                                rank1_visual_similarity=s1_r1_sim,
                            )
                        except DecisionContractError:
                            raise
                        except (ValueError, TypeError) as exc:
                            raise SchemaContractViolationError(str(exc)) from exc

                slot_ev = backend_evidence.get(
                    qid, injected_ev_choice if qid != evidence_slot_id else ""
                )
                inferred_flag = (
                    self.escalate_on_inferred_evidence
                    and qid != evidence_slot_id
                    and slot_ev in _INFERRED_EVIDENCE_LABELS
                )
                voi_esc = False
                if qid != evidence_slot_id and self.voi_error_cost is not None:
                    try:
                        voi_result = compute_bayes_value_of_information(
                            fused_dist,
                            error_cost=self.voi_error_cost,
                            expected_stage2_accuracy=self.voi_stage2_expected_accuracy,
                            stage2_rpc_cost_usd=self.voi_stage2_rpc_cost_usd,
                            latency_cost_usd=self.voi_latency_cost_usd,
                        )
                    except DecisionContractError:
                        raise
                    except (ValueError, TypeError) as exc:
                        raise SchemaContractViolationError(str(exc)) from exc
                    voi_esc = voi_result.should_escalate

                uniform_rescue_candidate = (
                    qid != evidence_slot_id
                    and slot_stage1_uniform[qid]
                    and self.stage2_backend is not None
                )
                if qid != evidence_slot_id and (
                    should_esc
                    or inferred_flag
                    or conformal_esc
                    or voi_esc
                    or uniform_rescue_candidate
                ):
                    escalated_qids.append(qid)
                    if should_esc:
                        escalation_reasons.append(
                            f"{qid}:h_raw={h_raw:.4f}>={self.hesitation_threshold}"
                        )
                    if inferred_flag:
                        escalation_reasons.append(f"{qid}:evidence={slot_ev}")
                    if conformal_esc:
                        escalation_reasons.append(
                            f"{qid}:conformal_set_size={len(slot_conformal_set)}"
                        )
                    if voi_esc:
                        escalation_reasons.append(f"{qid}:voi_positive")

                if predicted in self.oos_keys:
                    slot_state = DecisionTerminalState.ABSTAIN_OOS
                    f_cat = FailureCategory.ABSTAINED_OOS
                elif guard_name != "none":
                    slot_state = DecisionTerminalState.GUARD_OVERRIDDEN
                    f_cat = FailureCategory.NONE
                else:
                    slot_state = DecisionTerminalState.STAGE1_RESOLVED
                    f_cat = FailureCategory.NONE

                slots_out[qid] = SlotReadout(
                    slot_id=qid,
                    predicted=predicted,
                    probabilities=fused_dist,
                    raw_probabilities=raw_dist,
                    h_raw=h_raw,
                    confidence=1.0 - h_raw,
                    escalated=False,
                    guard_applied=guard_name,
                    backend_name=self.stage1_backend.name,
                    evidence=slot_ev,
                    terminal_state=slot_state,
                    failure_category=f_cat,
                    conformal_set=slot_conformal_set,
                    epistemic_variance=float(stage1_epistemic.get(qid, 0.0)),
                )

            # 5. Optional Stage-2 Frontier Escalation on Hesitant, Conformal-Ambiguous,
            # VoI-Positive, Inferred-Evidence, or Uniform-Blocked Stage-1 Slots
            did_escalate = False
            if escalated_qids and self.stage2_backend is not None:
                executable_escalated_qids: list[str] = []
                had_negative_transfer_block = False
                for qid in escalated_qids:
                    slot_profile = self._slot_competence_profile(qid, questions)
                    slot_blocked = (
                        active_questions[qid].type == "choice"
                        and self._is_slot_negative_transfer(slot_profile)
                    )
                    if slot_blocked and not slot_stage1_uniform.get(qid, False):
                        had_negative_transfer_block = True
                    else:
                        if slot_blocked and slot_stage1_uniform.get(qid, False):
                            escalation_reasons.append(f"{qid}:stage1_uniform_abstention_rescue")
                        executable_escalated_qids.append(qid)
                if had_negative_transfer_block:
                    escalation_reasons.append("domain_competence:negative_transfer_short_circuit")

                if not executable_escalated_qids:
                    local_stage2_abort.set()
                else:
                    if (time.perf_counter() - t0) >= self.sla_timeout_sec:
                        raise UpstreamTransientError(
                            f"SLA budget ({self.sla_timeout_sec:.1f}s) exhausted prior to Stage-2 escalation"
                        )
                    did_escalate = True
                    stage2_dists: dict[str, Mapping[str, float]] = {}
                    pruned_qids: set[str] = set()

                    covered_by_speculative = [
                        qid for qid in executable_escalated_qids if qid in speculative_qids
                    ]
                    if speculative_future is not None and covered_by_speculative:
                        remaining_sla = self.sla_timeout_sec - (time.perf_counter() - t0)
                        if remaining_sla <= 0.0:
                            local_stage2_abort.set()
                            raise UpstreamTransientError(
                                f"Stage-2 exceeded SLA budget ({self.sla_timeout_sec:.1f}s)"
                            )
                        if cancel_event is None:
                            try:
                                spec_result = speculative_future.result(timeout=remaining_sla)
                            except cf.TimeoutError as exc:
                                local_stage2_abort.set()
                                raise UpstreamTransientError(
                                    f"Stage-2 exceeded SLA budget ({self.sla_timeout_sec:.1f}s)"
                                ) from exc
                        else:
                            while True:
                                if stage1_cancel_token.is_set():
                                    local_stage2_abort.set()
                                    raise cf.CancelledError(
                                        "Decision evaluation cancelled during speculative Stage 2"
                                    )
                                remaining_sla = self.sla_timeout_sec - (time.perf_counter() - t0)
                                if remaining_sla <= 0.0:
                                    local_stage2_abort.set()
                                    raise UpstreamTransientError(
                                        f"Stage-2 exceeded SLA budget ({self.sla_timeout_sec:.1f}s)"
                                    )
                                try:
                                    spec_result = speculative_future.result(
                                        timeout=min(0.02, remaining_sla)
                                    )
                                    break
                                except cf.TimeoutError:
                                    continue
                        if not isinstance(spec_result, Mapping):
                            raise SchemaContractViolationError(
                                "Stage-2 backend returned non-mapping response"
                            )
                        for qid in covered_by_speculative:
                            if qid in spec_result:
                                stage2_dists[qid] = spec_result[qid]
                    else:
                        local_stage2_abort.set()

                    two_phase_qids = [
                        qid for qid in executable_escalated_qids if qid not in stage2_dists
                    ]
                    if two_phase_qids:
                        esc_questions: dict[str, DecisionQuestion] = {}
                        for qid in two_phase_qids:
                            base_question = active_questions[qid]
                            if (
                                self.stage2_prune_top_k >= 2
                                and base_question.type == "choice"
                                and len(base_question.option_keys()) > self.stage2_prune_top_k
                            ):
                                esc_questions[qid] = prune_choice_top_k(
                                    base_question,
                                    slots_out[qid].probabilities,
                                    self.stage2_prune_top_k,
                                )
                                pruned_qids.add(qid)
                            else:
                                esc_questions[qid] = base_question
                        two_phase_result = self._invoke_backend_score_questions(
                            self.stage2_backend,
                            state,
                            esc_questions,
                            images,
                            stage1_cancel_token,
                        )
                        if (time.perf_counter() - t0) > self.sla_timeout_sec:
                            raise UpstreamTransientError(
                                f"Stage-2 exceeded SLA budget ({self.sla_timeout_sec:.1f}s)"
                            )
                        if not isinstance(two_phase_result, Mapping):
                            raise SchemaContractViolationError(
                                "Stage-2 backend returned non-mapping response"
                            )
                        for qid in two_phase_qids:
                            if qid in two_phase_result:
                                stage2_dists[qid] = two_phase_result[qid]

                    s2_evidence: Mapping[str, str] = (
                        getattr(self.stage2_backend, "last_evidence", {}) or {}
                    )
                    s2_epistemic: Mapping[str, float] = (
                        getattr(self.stage2_backend, "last_epistemic_variance", {}) or {}
                    )
                    for qid in executable_escalated_qids:
                        raw_s2_sub = _validate_slot_distribution(
                            stage2_dists.get(qid), f"Stage-2 slot {qid!r}"
                        )
                        stage2_is_uniform = is_uniform_distribution(raw_s2_sub)
                        full_slot_keys = active_questions[qid].option_keys()
                        was_pruned = qid in pruned_qids
                        if was_pruned:
                            raw_s2_dist = {
                                opt_key: float(raw_s2_sub.get(opt_key, 0.0))
                                for opt_key in full_slot_keys
                            }
                        else:
                            raw_s2_dist = raw_s2_sub
                        raw_s2_sum = sum(raw_s2_dist.values())
                        norm_s2_dist = (
                            raw_s2_dist
                            if abs(raw_s2_sum - 1.0) <= 1e-12 and not was_pruned
                            else {
                                opt_key: val / raw_s2_sum
                                for opt_key, val in raw_s2_dist.items()
                            }
                        )
                        slot_profile = self._slot_competence_profile(qid, questions)
                        s1_is_uniform = slot_stage1_uniform.get(qid, False)

                        if s1_is_uniform:
                            s2_dist = norm_s2_dist
                        elif stage2_is_uniform:
                            s2_dist = dict(slots_out[qid].probabilities)
                            escalation_reasons.append(
                                f"{qid}:stage2_uniform_fallback_preserved_stage1"
                            )
                        elif self.use_dawid_skene_poe_weights and slot_profile is not None:
                            slot_num_options = max(
                                slot_profile.num_options,
                                len(questions[qid].option_keys()) if qid in questions else 2,
                            )
                            ds_w1, ds_w2 = compute_dawid_skene_poe_weights(
                                stage1_accuracy=slot_profile.stage1_accuracy,
                                stage2_accuracy=slot_profile.stage2_accuracy,
                                num_options=slot_num_options,
                            )
                            ds_total = ds_w1 + ds_w2
                            convex_w1 = ds_w1 / ds_total
                            convex_w2 = ds_w2 / ds_total
                            s1_probs_for_slot = slots_out[qid].probabilities
                            eps_poe = 1e-12
                            fused_s2_logits = {
                                opt_key: (
                                    convex_w1
                                    * math.log(
                                        max(eps_poe, float(s1_probs_for_slot.get(opt_key, eps_poe)))
                                    )
                                    + convex_w2 * math.log(max(eps_poe, float(s2_prob)))
                                )
                                for opt_key, s2_prob in norm_s2_dist.items()
                            }
                            max_s2_logit = max(fused_s2_logits.values())
                            s2_exps = {
                                opt_key: math.exp(val - max_s2_logit)
                                for opt_key, val in fused_s2_logits.items()
                            }
                            s2_denom = sum(s2_exps.values())
                            s2_dist = {opt_key: val / s2_denom for opt_key, val in s2_exps.items()}
                        else:
                            s2_dist = norm_s2_dist

                        s2_h = normalized_entropy(s2_dist)
                        s2_pred = max(s2_dist.items(), key=lambda kv: kv[1])[0]
                        s2_guard_name = "none"
                        if qid != evidence_slot_id:
                            s2_packs, s2_dec_pack, s2_ven, s2_r1_id, s2_r1_sim = (
                                self._resolve_slot_layer5_args(
                                    qid,
                                    slot_context_override=layer5_slot_context,
                                    candidate_pack_sizes=candidate_pack_sizes,
                                    decoded_pack_size=decoded_pack_size,
                                    visual_energies=visual_energies,
                                    rank1_id=rank1_id,
                                    rank1_visual_similarity=rank1_visual_similarity,
                                )
                            )
                            slot_allowed_s2 = set(active_questions[qid].option_keys())
                            if s2_packs:
                                s2_packs = (
                                    {k: v for k, v in s2_packs.items() if k in slot_allowed_s2}
                                    or None
                                )
                            if s2_r1_id is not None and s2_r1_id not in slot_allowed_s2:
                                s2_r1_id = None
                            if s2_packs or s2_ven or s2_r1_sim is not None:
                                try:
                                    s2_pred, s2_guard_name = apply_layer5_deterministic_guards(
                                        chosen_id=s2_pred,
                                        raw_probs=s2_dist,
                                        candidate_pack_sizes=s2_packs,
                                        decoded_pack_size=s2_dec_pack,
                                        visual_energies=s2_ven,
                                        rank1_id=s2_r1_id,
                                        rank1_visual_similarity=s2_r1_sim,
                                    )
                                except DecisionContractError:
                                    raise
                                except (ValueError, TypeError) as exc:
                                    raise SchemaContractViolationError(str(exc)) from exc
                        if s2_pred in self.oos_keys:
                            s2_term = DecisionTerminalState.ABSTAIN_OOS
                        elif s2_guard_name != "none":
                            s2_term = DecisionTerminalState.GUARD_OVERRIDDEN
                        else:
                            s2_term = DecisionTerminalState.STAGE2_VERIFIED
                        slots_out[qid] = SlotReadout(
                            slot_id=qid,
                            predicted=s2_pred,
                            probabilities=s2_dist,
                            raw_probabilities=raw_s2_dist,
                            h_raw=s2_h,
                            confidence=1.0 - s2_h,
                            escalated=True,
                            guard_applied=s2_guard_name,
                            backend_name=self.stage2_backend.name,
                            evidence=s2_evidence.get(qid, slots_out[qid].evidence),
                            passes_used=2,
                            terminal_state=s2_term,
                            failure_category=(
                                FailureCategory.ABSTAINED_OOS
                                if s2_term == DecisionTerminalState.ABSTAIN_OOS
                                else FailureCategory.NONE
                            ),
                            conformal_set=list(slots_out[qid].conformal_set),
                            epistemic_variance=float(
                                s2_epistemic.get(qid, slots_out[qid].epistemic_variance)
                            ),
                        )
            else:
                local_stage2_abort.set()
        finally:
            local_stage2_abort.set()
            if speculative_executor is not None:
                speculative_executor.shutdown(wait=False, cancel_futures=True)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        non_ev_states = [
            s.terminal_state for sid, s in slots_out.items() if sid != evidence_slot_id
        ]
        if any(st == DecisionTerminalState.ABSTAIN_OOS for st in non_ev_states):
            overall_state = DecisionTerminalState.ABSTAIN_OOS
        elif any(st == DecisionTerminalState.GUARD_OVERRIDDEN for st in non_ev_states):
            overall_state = DecisionTerminalState.GUARD_OVERRIDDEN
        elif did_escalate:
            overall_state = DecisionTerminalState.STAGE2_VERIFIED
        else:
            overall_state = DecisionTerminalState.STAGE1_RESOLVED

        merged_raw_metadata: dict[str, Any] = {}
        stage1_meta_raw = getattr(self.stage1_backend, "last_raw_metadata", None)
        stage2_meta_raw = (
            getattr(self.stage2_backend, "last_raw_metadata", None)
            if did_escalate and self.stage2_backend is not None
            else None
        )
        if isinstance(stage1_meta_raw, Mapping) and stage1_meta_raw:
            merged_raw_metadata = copy.deepcopy(dict(stage1_meta_raw))
        if isinstance(stage2_meta_raw, Mapping) and stage2_meta_raw:
            s1_usage = merged_raw_metadata.get("usage_metadata")
            s2_usage = stage2_meta_raw.get("usage_metadata")
            s1_tokens = (
                int(s1_usage.get("total_input_tokens", 0))
                if isinstance(s1_usage, Mapping)
                else 0
            )
            s2_tokens = (
                int(s2_usage.get("total_input_tokens", 0))
                if isinstance(s2_usage, Mapping)
                else 0
            )
            merged_raw_metadata["stage1_model_version"] = merged_raw_metadata.get("model_version")
            if "model_version" in stage2_meta_raw:
                merged_raw_metadata["model_version"] = stage2_meta_raw["model_version"]
            merged_raw_metadata["usage_metadata"] = {
                "total_input_tokens": s1_tokens + s2_tokens,
                "stage1_input_tokens": s1_tokens,
                "stage2_input_tokens": s2_tokens,
            }
            if isinstance(stage2_meta_raw.get("slots"), Mapping):
                existing_slots = dict(merged_raw_metadata.get("slots") or {})
                existing_slots.update(copy.deepcopy(dict(stage2_meta_raw["slots"])))
                merged_raw_metadata["slots"] = existing_slots

        result = DecisionResult(
            slots=slots_out,
            evidence_slot_id=evidence_slot_id,
            escalated=did_escalate,
            escalation_reasons=escalation_reasons,
            latency_ms=elapsed_ms,
            backend_name=(
                self.stage2_backend.name if did_escalate and self.stage2_backend else self.stage1_backend.name
            ),
            raw_metadata=merged_raw_metadata,
            terminal_state=overall_state,
            failure_category=(
                FailureCategory.ABSTAINED_OOS
                if overall_state == DecisionTerminalState.ABSTAIN_OOS
                else FailureCategory.NONE
            ),
            cache_hit=False,
            cache_key=cache_key,
        )
        if can_use_cache and self.response_cache is not None:
            self.response_cache.put(cache_key, result, tenant_id=tenant_id)
        return result
