"""Kiểm thử audit/llm.py bằng một máy chủ HTTP cục bộ dựng trong test.

Không gọi API thật, không cần khóa thật, không đọc file .env của người dùng.
Máy chủ giả chỉ trả các phản hồi được kịch bản sẵn để kiểm tra cách LLMClient
đọc phản hồi, thử lại và báo lỗi.
"""

import json
import socket
import threading
import time
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from audit.llm import (MAX_RETRY_AFTER, Config, FakeClient, FatalAPIError, LLMClient,
                       LLMResponse, host_of, load_config, same_provider)

SECRET = "sk-or-v1-bi-mat-khong-duoc-lo-12345"


class ScriptedServer:
    """Máy chủ trả lần lượt các phản hồi trong `script`.

    Mỗi phần tử: (status, body, delay) hoặc (status, body, delay, headers).
    """

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                outer.requests.append({
                    "method": self.command,
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": json.loads(body) if body else None,
                })
                item = outer.script.pop(0) if outer.script else (500, {}, 0)
                status, payload, delay = item[:3]
                headers = item[3] if len(item) > 3 else {}
                if delay:
                    time.sleep(delay)
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    for k, v in headers.items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            do_POST = _reply
            do_GET = _reply

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/api/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    servers = []

    def make(script):
        s = ScriptedServer(script)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


def ok_body(text="Canberra là thủ đô của Úc.", usage=True, provider="DeepInfra"):
    body = {"id": "gen-1", "choices": [{"message": {"role": "assistant", "content": text}}]}
    if provider:
        body["provider"] = provider
    if usage:
        body["usage"] = {"prompt_tokens": 31, "completion_tokens": 12, "cost": 0.0000022}
    return body


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SleepRecorder:
    def __init__(self):
        self.waits = []

    def __call__(self, seconds):
        self.waits.append(seconds)


def client_for(url, provider="deepinfra", **kw):
    kw.setdefault("sleep", SleepRecorder())
    return LLMClient(url, SECRET, provider=provider, **kw)


# --- Body gửi đi ------------------------------------------------------------

def test_success_parses_text_tokens_cost_provider_and_sends_openai_payload(server):
    s = server([(200, ok_body(), 0)])
    resp = client_for(s.url).chat("google/gemma-3-4b-it", "hệ thống", "câu hỏi")

    assert resp == LLMResponse("Canberra là thủ đô của Úc.", 31, 12, resp.seconds,
                               cost_usd=0.0000022, provider="DeepInfra", error=None)
    assert resp.ok and resp.seconds >= 0
    req = s.requests[0]
    assert req["method"] == "POST"
    assert req["path"] == "/api/v1/chat/completions"
    assert req["auth"] == f"Bearer {SECRET}"
    body = req["body"]
    assert body["model"] == "google/gemma-3-4b-it"
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 512
    assert body["messages"] == [
        {"role": "system", "content": "hệ thống"},
        {"role": "user", "content": "câu hỏi"},
    ]


def test_provider_is_pinned_without_fallbacks_when_set(server):
    s = server([(200, ok_body(), 0)])
    client_for(s.url, provider="deepinfra").chat("m", "s", "u")
    assert s.requests[0]["body"]["provider"] == {"order": ["deepinfra"],
                                                 "allow_fallbacks": False}


@pytest.mark.parametrize("provider", [None, ""])
def test_provider_field_absent_when_empty(server, provider):
    s = server([(200, ok_body(), 0)])
    client_for(s.url, provider=provider).chat("m", "s", "u")
    assert "provider" not in s.requests[0]["body"]


def test_missing_usage_and_provider_give_none_not_estimate(server):
    s = server([(200, ok_body(usage=False, provider=None), 0)])
    resp = client_for(s.url).chat("m", "s", "u")
    assert resp.ok
    assert resp.prompt_tokens is None and resp.completion_tokens is None
    assert resp.cost_usd is None and resp.provider is None


def test_trailing_slash_in_base_url(server):
    s = server([(200, ok_body(), 0)])
    assert client_for(s.url + "/").chat("m", "s", "u").ok
    assert s.requests[0]["path"] == "/api/v1/chat/completions"


# --- Thử lại ----------------------------------------------------------------

@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_retries_then_succeeds(server, status):
    s = server([(status, {"error": {"message": "bận"}}, 0), (status, {}, 0),
                (200, ok_body(), 0)])
    resp = client_for(s.url).chat("m", "s", "u")
    assert resp.ok
    assert len(s.requests) == 3  # 1 lần đầu + 2 lần thử lại


def test_backoff_increases_between_retries(server):
    s = server([(500, {}, 0)] * 3)
    sleep = SleepRecorder()
    client_for(s.url, sleep=sleep, backoff=1.0).chat("m", "s", "u")
    assert sleep.waits == [1.0, 2.0]


def test_retry_after_seconds_is_respected(server):
    s = server([(429, {}, 0, {"Retry-After": "7"}), (200, ok_body(), 0)])
    sleep = SleepRecorder()
    assert client_for(s.url, sleep=sleep).chat("m", "s", "u").ok
    assert sleep.waits == [7.0]


def test_retry_after_http_date_is_respected(server):
    when = formatdate(time.time() + 5, usegmt=True)
    s = server([(503, {}, 0, {"Retry-After": when}), (200, ok_body(), 0)])
    sleep = SleepRecorder()
    assert client_for(s.url, sleep=sleep).chat("m", "s", "u").ok
    assert 2.0 <= sleep.waits[0] <= 5.5


def test_retry_after_is_capped(server):
    s = server([(429, {}, 0, {"Retry-After": "3600"}), (200, ok_body(), 0)])
    sleep = SleepRecorder()
    client_for(s.url, sleep=sleep).chat("m", "s", "u")
    assert sleep.waits == [MAX_RETRY_AFTER]


def test_seconds_counts_only_the_successful_call(server):
    s = server([(500, {}, 0.4), (200, ok_body(), 0)])
    resp = client_for(s.url).chat("m", "s", "u")
    assert resp.ok and resp.seconds < 0.35


def test_gives_up_after_two_retries(server):
    s = server([(500, {"error": {"message": "hỏng"}}, 0)] * 5)
    resp = client_for(s.url).chat("m", "s", "u")
    assert not resp.ok
    assert len(s.requests) == 3
    assert "500" in resp.error and "đã thử 3 lần" in resp.error
    assert resp.text == ""


@pytest.mark.parametrize("status", [400, 404])
def test_400_and_404_are_not_retried_and_do_not_stop_run(server, status):
    s = server([(status, {"error": {"message": "x"}}, 0)] * 3)
    resp = client_for(s.url).chat("m", "s", "u")
    assert not resp.ok
    assert len(s.requests) == 1


def test_timeout_is_retried_and_reported(server):
    s = server([(200, ok_body(), 1.0)] * 3)
    resp = client_for(s.url, timeout=0.2).chat("m", "s", "u")
    assert not resp.ok
    assert "Hết thời gian chờ" in resp.error
    assert len(s.requests) == 3


# --- 401, 402: dừng cả lượt -------------------------------------------------

def test_401_stops_run_with_clear_message_and_is_not_retried(server):
    s = server([(401, {"error": {"message": "No auth credentials found"}}, 0)] * 3)
    with pytest.raises(FatalAPIError) as exc:
        client_for(s.url).chat("m", "s", "u")
    assert exc.value.status == 401
    assert "API_KEY" in exc.value.message and "--resume" in exc.value.message
    assert len(s.requests) == 1


def test_402_stops_run_with_clear_message_and_is_not_retried(server):
    s = server([(402, {"error": {"message": "Insufficient credits"}}, 0)] * 3)
    with pytest.raises(FatalAPIError) as exc:
        client_for(s.url).chat("m", "s", "u")
    assert exc.value.status == 402
    assert "Nạp thêm" in exc.value.message and "--resume" in exc.value.message
    assert len(s.requests) == 1


def test_missing_key_stops_before_any_request(server):
    s = server([(200, ok_body(), 0)])
    with pytest.raises(FatalAPIError) as exc:
        LLMClient(s.url, "", provider="deepinfra").chat("m", "s", "u")
    assert "API_KEY" in exc.value.message
    assert s.requests == []


# --- Thông báo lỗi rõ ràng --------------------------------------------------

def test_no_network_gives_clear_message_without_crashing():
    url = f"http://127.0.0.1:{free_port()}/api/v1"
    resp = client_for(url).chat("m", "s", "u")
    assert not resp.ok
    assert "Không kết nối được tới 127.0.0.1" in resp.error
    assert "mạng" in resp.error


def test_404_mentions_model_and_provider(server):
    body = {"error": {"message": "No endpoints found for google/gemma-3-4b-it."}}
    s = server([(404, body, 0)])
    resp = client_for(s.url).chat("google/gemma-3-4b-it", "s", "u")
    assert "404" in resp.error and "google/gemma-3-4b-it" in resp.error
    assert "deepinfra" in resp.error and "PROVIDER" in resp.error


@pytest.mark.parametrize("body", [b"not json", {"foo": 1}, {"choices": []}])
def test_malformed_response(server, body):
    s = server([(200, body, 0)])
    resp = client_for(s.url).chat("m", "s", "u")
    assert not resp.ok and "định dạng" in resp.error


def test_error_object_inside_200_is_reported(server):
    s = server([(200, {"error": {"message": "upstream lỗi"}}, 0)])
    resp = client_for(s.url).chat("m", "s", "u")
    assert not resp.ok and "upstream lỗi" in resp.error


def test_no_ollama_leftovers_in_messages(server):
    s = server([(404, {}, 0)])
    msgs = [client_for(s.url).chat("m", "s", "u").error,
            client_for(f"http://127.0.0.1:{free_port()}/api/v1").chat("m", "s", "u").error]
    for m in msgs:
        assert "ollama" not in m.lower()


def test_api_key_never_appears_in_errors_or_repr(server):
    echo = {"error": {"message": f"bad key {SECRET}"}}
    s = server([(400, echo, 0), (404, echo, 0), (401, echo, 0), (402, echo, 0)]
               + [(500, echo, 0)] * 3)
    c = client_for(s.url)
    messages = [c.chat("m", "s", "u").error, c.chat("m", "s", "u").error]
    for _ in range(2):
        with pytest.raises(FatalAPIError) as exc:
            c.chat("m", "s", "u")
        messages.append(str(exc.value))
    messages.append(c.chat("m", "s", "u").error)
    messages.append(client_for(f"http://127.0.0.1:{free_port()}/api/v1").chat("m", "s", "u").error)
    # Máy chủ nhắc lại khóa trong thông báo của nó: phần đó phải được che.
    assert len(messages) == 6
    for m in messages:
        assert m and SECRET not in m
    assert "<khóa đã ẩn>" in messages[0]
    assert SECRET not in repr(c)
    cfg = Config("https://x/api/v1", SECRET, "a", "b", "deepinfra")
    assert SECRET not in repr(cfg)


# --- Kiểm tra kết nối --------------------------------------------------------

def test_check_connection_ok_uses_key_endpoint(server):
    s = server([(200, {"data": {"label": "x"}}, 0)])
    ok, msg = client_for(s.url).check_connection()
    assert ok and "127.0.0.1" in msg
    assert s.requests[0]["method"] == "GET"
    assert s.requests[0]["path"] == "/api/v1/key"


def test_check_connection_bad_key(server):
    s = server([(401, {}, 0)])
    ok, msg = client_for(s.url).check_connection()
    assert not ok and "API_KEY" in msg


def test_check_connection_no_key_makes_no_request(server):
    s = server([(200, {}, 0)])
    ok, msg = LLMClient(s.url, "").check_connection()
    assert not ok and "API_KEY" in msg and s.requests == []


def test_check_connection_no_network():
    ok, msg = client_for(f"http://127.0.0.1:{free_port()}/api/v1").check_connection()
    assert not ok and "Không kết nối được" in msg


# --- Cấu hình ----------------------------------------------------------------

ENV_KEYS = ["BASE_URL", "API_KEY", "MODEL_SMALL", "MODEL_LARGE", "PROVIDER"]


def clear_env(monkeypatch):
    # setenv trước để monkeypatch ghi nhận và khôi phục trạng thái gốc sau test,
    # kể cả các biến mà load_dotenv vừa đặt.
    for k in ENV_KEYS:
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)


def test_load_config_from_dotenv_file(tmp_path, monkeypatch):
    clear_env(monkeypatch)
    env = tmp_path / ".env"
    env.write_text("BASE_URL=https://openrouter.ai/api/v1\nAPI_KEY=sk-test\n"
                   "MODEL_SMALL=google/gemma-3-4b-it\nMODEL_LARGE=google/gemma-3-27b-it\n"
                   "PROVIDER=deepinfra\n", encoding="utf-8")
    cfg = load_config(env)
    assert cfg.base_url_host == "openrouter.ai"
    assert cfg.api_key == "sk-test" and cfg.provider == "deepinfra"
    assert (cfg.model_small, cfg.model_large) == ("google/gemma-3-4b-it", "google/gemma-3-27b-it")
    assert LLMClient.from_config(cfg).provider == "deepinfra"


def test_load_config_empty_provider_and_key(tmp_path, monkeypatch):
    clear_env(monkeypatch)
    env = tmp_path / ".env"
    env.write_text("API_KEY=\nPROVIDER=\n", encoding="utf-8")
    cfg = load_config(env)
    assert cfg.api_key == "" and cfg.provider is None
    assert cfg.base_url == "https://openrouter.ai/api/v1"


# --- Tiện ích và FakeClient --------------------------------------------------

def test_host_of_strips_scheme_and_path():
    assert host_of("https://openrouter.ai/api/v1") == "openrouter.ai"
    assert host_of("http://127.0.0.1:8080/v1") == "127.0.0.1"


def test_same_provider_ignores_case():
    assert same_provider("deepinfra", "DeepInfra")
    assert not same_provider("deepinfra", "Together")
    assert not same_provider("deepinfra", None)


def test_fake_client_is_marked_simulated_and_records_calls():
    fake = FakeClient(lambda m, s, u: f"{m}:{u}")
    resp = fake.chat("nho", "sys", "hỏi")
    assert FakeClient.simulated is True and LLMClient.simulated is False
    assert resp.text == "nho:hỏi" and resp.ok
    assert resp.cost_usd is None and resp.provider is None
    assert fake.calls == [{"model": "nho", "system": "sys", "user": "hỏi", "temperature": 0.0}]


def test_fake_client_turns_exceptions_into_error_but_passes_fatal():
    def boom(m, s, u):
        raise RuntimeError("hỏng")

    def broke(m, s, u):
        raise FatalAPIError(402, "hết tiền")

    assert "hỏng" in FakeClient(boom).chat("m", "s", "u").error
    with pytest.raises(FatalAPIError):
        FakeClient(broke).chat("m", "s", "u")
