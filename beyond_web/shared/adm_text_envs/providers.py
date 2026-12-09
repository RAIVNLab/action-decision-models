import json
import os
import sys
import time
from pathlib import Path

import requests
from urllib.parse import urlsplit
import ipaddress

from .core import usage_cost, append_jsonl, load_credentials, json_hash
from .reference import integration, selection_messages, teacher_payload, PROTOCOL
from .context_limit import parse_context_error


class ProviderError(RuntimeError):
    pass


class ContextWindowExceeded(ProviderError):
    """The local actor explicitly rejected a request exceeding its context window."""
    def __init__(self, message, details):
        super().__init__(message)
        self.details = details


class LocalTransportError(ProviderError):
    """A local inference request exhausted its bounded transport retries."""


class TransientHTTPError(ProviderError):
    """An explicit retryable HTTP response exhausted the existing retries."""


def loopback_http_options(url):
    """Keep same-node model traffic local even when the shell exports a proxy."""
    host = urlsplit(url).hostname
    local = host == 'localhost'
    if not local:
        try:
            local = ipaddress.ip_address(host).is_loopback
        except (ValueError, TypeError):
            pass
    return {'proxies': {'http': '', 'https': '', 'all': ''}} if local else {}


def transport_event(url, payload, key, exc, attempt, retry):
    from urllib.parse import urlsplit
    causes = []
    current = exc
    while isinstance(current, BaseException) and len(causes) < 8:
        causes.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    event = {'timestamp': time.time(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
             'endpoint_host': urlsplit(url).hostname, 'model': payload.get('model'),
             'request_hash': json_hash(payload), 'candidate_seed': payload.get('seed'),
             'attempt': attempt + 1, 'exception_types': causes, 'will_retry': retry,
             'provider': 'teacher' if key else 'local',
             'possible_unreported_provider_charge': bool(key)}
    if getattr(exc, 'response', None) is not None:
        event['http_status'] = exc.response.status_code
    # Never persist headers, credentials, image payloads, or exception messages.
    if os.environ.get('ADM_STORAGE'):
        append_jsonl(Path(os.environ['ADM_STORAGE']) / 'provider_transport_events.jsonl', event)
    print(json.dumps({'provider_transport_event': event}), file=sys.stderr, flush=True)


def post_json(url, payload, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    for attempt in range(3):
        try:
            # Local actor queues can contain many independently sampled candidates.
            # Allow queued inference to finish without resampling; teacher timeout stays fixed.
            response = requests.post(url, json=payload, headers=headers,
                                     timeout=(15, 900 if key is None else 180), **loopback_http_options(url))
        except requests.RequestException as exc:
            local_transient = key is None and isinstance(exc, (requests.ConnectionError, requests.Timeout))
            retry = local_transient and attempt < 2
            transport_event(url, payload, key, exc, attempt, retry)
            if retry:
                # Repeat exactly the same seeded request; do not replace a
                # returned candidate or change the candidate pool size.
                time.sleep(2 ** (attempt + 1))
                continue
            if local_transient:
                raise LocalTransportError(type(exc).__name__) from None
            # Remote timeouts may already be billed; retain the event rather
            # than silently making a second paid request with unknown usage.
            raise ProviderError(type(exc).__name__) from None
        transient_http = response.status_code in (429, 500, 502, 503, 504)
        if transient_http:
            transport_event(url, payload, key, requests.HTTPError(response=response), attempt, attempt < 2)
            if attempt < 2:
                time.sleep(2 ** (attempt+1))
                continue
        if not response.ok:
            try:
                error = response.json().get("error", {})
                code = error.get("code", error.get("type", "unknown"))
                message = str(error.get("message", ""))
                if key:
                    message = message.replace(key, "[redacted]")
            except (ValueError, AttributeError):
                code = "non_json_error"
                message = ""
            details = parse_context_error(message) if key is None and response.status_code == 400 else None
            if details and details['requested_output_tokens'] == payload.get('max_tokens'):
                details.update(request_hash=json_hash(payload), candidate_seed=payload.get('seed'))
                raise ContextWindowExceeded(f"HTTP 400: {code}: {message[:350]}", details)
            error_type = TransientHTTPError if transient_http else ProviderError
            raise error_type(f"HTTP {response.status_code}: {code}: {message[:350]}")
        return response.json()
    raise ProviderError("Retry limit")


class GPTSelector:
    def __init__(self, config):
        load_credentials()
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise ProviderError("OPENAI_API_KEY missing")
        self.config = config
        self.cache = Path(config["storage"]) / "teacher_cache" / PROTOCOL
        self.cache.mkdir(parents=True, exist_ok=True)
        self.ledger = Path(config["storage"]) / "api_usage.jsonl"

    def select(self, obs, history, candidates):
        messages = selection_messages(obs, history, candidates)
        payload = teacher_payload(self.config, messages)
        digest = json_hash(payload)
        path = self.cache / (digest + ".json")
        if path.exists():
            saved = json.loads(path.read_text())
            index = integration.parse_selection(saved["text"], len(candidates))
            return index, dict(saved, cache_hit=True, charged_usd=0)
        started = time.monotonic()
        data = post_json('https://api.openai.com/v1/chat/completions', payload, self.key)
        choice = data['choices'][0]
        text = choice['message'].get('content') or ''
        usage = data.get('usage', {})
        # Normalized fields keep the global ledger compatible with old records.
        normalized = {'input_tokens': usage.get('prompt_tokens', 0),
                      'output_tokens': usage.get('completion_tokens', 0),
                      'input_tokens_details': usage.get('prompt_tokens_details', {}),
                      'output_tokens_details': usage.get('completion_tokens_details', {})}
        cost = usage_cost(normalized, self.config['pricing_usd_per_million'])
        entry = {'request_hash': digest, 'id': data.get('id'), 'model': data.get('model'),
                 'usage': normalized, 'raw_usage': usage, 'charged_usd': cost,
                 'pricing_usd_per_million': self.config['pricing_usd_per_million'],
                 'latency_seconds': time.monotonic()-started, 'timestamp': time.time(),
                 'finish_reason': choice.get('finish_reason'), 'protocol': PROTOCOL}
        append_jsonl(self.ledger, entry)
        try:
            index, fallback = integration.parse_selection(text, len(candidates)), False
        except ValueError:
            index, fallback = 0, True
        record = {'text': text, 'model': data.get('model'), 'attempts': [entry],
                  'charged_usd': cost, 'cache_hit': False, 'fallback': fallback,
                  'protocol': PROTOCOL, 'prompt_hash': json_hash(messages)}
        if not fallback:
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(path)
        return index, record


class LocalSelector:
    def __init__(self, model, url):
        self.model, self.url = model, url.rstrip("/")

    def select(self, obs, history, candidates):
        messages = selection_messages(obs, history, candidates)
        payload = {"model": self.model, "messages": messages,
                   "temperature": 0, "max_tokens": 128,
                   "chat_template_kwargs": {"enable_thinking": False},
                   'response_format': {'type': 'json_schema', 'json_schema': {
                       'name': 'vision_selection_nocot', 'strict': True,
                       'schema': integration.selection_schema(len(candidates))}}}
        started = time.monotonic()
        data = post_json(self.url + "/chat/completions", payload)
        raw = data["choices"][0]["message"]["content"]
        try:
            index, fallback = integration.parse_selection(raw, len(candidates)), False
        except ValueError:
            index, fallback = 0, True
        return index, {"text": raw, "usage": data.get("usage", {}), "fallback": fallback, "charged_usd": 0,
                       'model': data.get('model'), 'latency_seconds': time.monotonic() - started,
                       'finish_reason': data['choices'][0].get('finish_reason'),
                       'request_parameters': {k: v for k, v in payload.items() if k != 'messages'},
                       'protocol': PROTOCOL, 'prompt_hash': json_hash(messages)}
