"""Gọi mô hình qua OpenRouter (API tương thích OpenAI).

- `LLMClient`: gọi thật `POST {BASE_URL}/chat/completions`.
- `FakeClient`: CHỈ dùng cho kiểm thử. Mọi kết quả từ nó là dữ liệu giả lập
  (`simulated = True`) và không được trình bày như kết quả thật.
- `FatalAPIError`: lỗi 401 (sai/thiếu khóa) và 402 (hết tiền). Lỗi này phải
  dừng cả lượt kiểm định; nơi gọi lưu phần đã có rồi chạy tiếp bằng `--resume`.
  Mọi lỗi khác được trả trong `LLMResponse.error`, không làm dừng lượt.

Gọi thử mỗi mô hình một câu: `python -m audit.llm "Thủ đô của Úc là thành phố nào?"`
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Callable
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL_SMALL = "google/gemma-3-4b-it"
DEFAULT_MODEL_LARGE = "google/gemma-3-27b-it"

TIMEOUT_SECONDS = 120
MAX_RETRIES = 2          # số lần thử LẠI, tức tối đa 3 lần gửi
MAX_TOKENS = 512         # chặn câu trả lời dài bất thường
MAX_RETRY_AFTER = 60.0   # không chờ quá lâu dù máy chủ yêu cầu


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    seconds: float
    cost_usd: float | None = None
    provider: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class FatalAPIError(Exception):
    """401 hoặc 402: dừng cả lượt, vì gọi tiếp cũng sẽ hỏng y như vậy."""

    def __init__(self, status: int | None, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class Config:
    base_url: str
    api_key: str
    model_small: str
    model_large: str
    provider: str | None

    @property
    def base_url_host(self) -> str:
        return host_of(self.base_url)

    def __repr__(self) -> str:  # không để lộ khóa khi in cấu hình
        return (f"Config(base_url={self.base_url!r}, api_key=<ẩn>, "
                f"model_small={self.model_small!r}, model_large={self.model_large!r}, "
                f"provider={self.provider!r})")


def load_config(dotenv_path: str | os.PathLike | None = None) -> Config:
    """Đọc cấu hình từ `.env` (nếu có) và biến môi trường."""
    load_dotenv(dotenv_path)
    return Config(
        base_url=(os.getenv("BASE_URL") or DEFAULT_BASE_URL).strip(),
        api_key=(os.getenv("API_KEY") or "").strip(),
        model_small=(os.getenv("MODEL_SMALL") or DEFAULT_MODEL_SMALL).strip(),
        model_large=(os.getenv("MODEL_LARGE") or DEFAULT_MODEL_LARGE).strip(),
        provider=(os.getenv("PROVIDER") or "").strip() or None,
    )


def host_of(url: str) -> str:
    """Chỉ lấy tên máy chủ, dùng khi ghi cấu hình ra file kết quả."""
    return urlparse(url).hostname or url


def same_provider(expected: str | None, actual: str | None) -> bool:
    """So tên nhà cung cấp, bỏ qua hoa thường (OpenRouter trả "DeepInfra")."""
    if not expected or not actual:
        return False
    norm = lambda s: s.lower().replace(" ", "").replace("-", "")
    return norm(expected) == norm(actual)


class _RetryableError(Exception):
    """Lỗi mạng, 429 hoặc 5xx: được thử lại."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


MSG_MISSING_KEY = ("Chưa có API_KEY. Mở file .env, điền khóa OpenRouter của bạn vào dòng "
                   "API_KEY= rồi chạy lại.")
MSG_401 = ("Khóa API bị từ chối (mã 401): khóa sai, đã bị xóa hoặc bị vô hiệu hóa. "
           "Kiểm tra API_KEY trong file .env và trang Keys trên OpenRouter. "
           "Sửa xong thì chạy tiếp bằng --resume.")
MSG_402 = ("Tài khoản OpenRouter không đủ tiền hoặc khóa đã chạm giới hạn chi tiêu (mã 402). "
           "Nạp thêm tiền hoặc nâng giới hạn của khóa trên OpenRouter, "
           "rồi chạy tiếp bằng --resume.")


class LLMClient:
    simulated = False

    def __init__(
        self,
        base_url: str,
        api_key: str,
        provider: str | None = None,
        timeout: float = TIMEOUT_SECONDS,
        max_retries: int = MAX_RETRIES,
        backoff: float = 1.0,
        max_tokens: int = MAX_TOKENS,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key  # không bao giờ in ra hay ghi vào kết quả
        self.provider = provider or None
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.max_tokens = max_tokens
        self.session = session or requests.Session()
        self._sleep = sleep

    @classmethod
    def from_config(cls, cfg: Config, **kwargs) -> "LLMClient":
        return cls(cfg.base_url, cfg.api_key, provider=cfg.provider, **kwargs)

    def __repr__(self) -> str:
        return f"LLMClient(base_url={self.base_url!r}, provider={self.provider!r})"

    @property
    def host(self) -> str:
        return host_of(self.base_url)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def build_payload(self, model: str, system: str, user: str,
                      temperature: float = 0.0) -> dict:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
            "usage": {"include": True},  # xin OpenRouter trả usage.cost
        }
        if self.provider:
            payload["provider"] = {"order": [self.provider], "allow_fallbacks": False}
        return payload

    def chat(self, model: str, system: str, user: str,
             temperature: float = 0.0) -> LLMResponse:
        """Gửi một lượt hỏi.

        Lỗi thường được trả trong `error`. Riêng thiếu khóa, 401 và 402 thì ném
        `FatalAPIError` để nơi gọi dừng cả lượt.

        `seconds` là thời gian của lần gửi thành công, không gồm thời gian chờ
        giữa các lần thử lại. Thời gian này gồm cả độ trễ mạng và máy chủ.
        """
        if not self._api_key:
            raise FatalAPIError(None, MSG_MISSING_KEY)

        payload = self.build_payload(model, system, user, temperature)
        url = f"{self.base_url}/chat/completions"
        last_error = "Lỗi không xác định."
        retry_after: float | None = None

        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                self._sleep(self._wait_seconds(attempt, retry_after))
            retry_after = None
            start = time.perf_counter()
            try:
                resp = self.session.post(url, json=payload, headers=self._headers(),
                                         timeout=self.timeout)
                seconds = time.perf_counter() - start
                return self._parse(resp, model, seconds)
            except _RetryableError as exc:
                last_error = str(exc)
                retry_after = exc.retry_after
            except requests.exceptions.ConnectionError:
                last_error = self._connection_message()
            except requests.exceptions.Timeout:
                last_error = (f"Hết thời gian chờ ({self.timeout:g} giây) khi gọi mô hình "
                              f"'{model}'. Mạng chậm hoặc máy chủ đang quá tải.")
            except requests.exceptions.RequestException as exc:
                return LLMResponse("", None, None, 0.0,
                                   error=f"Lỗi khi gửi yêu cầu: {type(exc).__name__}.")

        tries = self.max_retries + 1
        return LLMResponse("", None, None, 0.0, error=f"{last_error} (đã thử {tries} lần)")

    def _wait_seconds(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(max(retry_after, 0.0), MAX_RETRY_AFTER)
        return self.backoff * (2 ** (attempt - 1))  # 1, 2, 4 ... giây

    def _connection_message(self) -> str:
        return (f"Không kết nối được tới {self.host}. Kiểm tra kết nối mạng "
                "(thử mở https://openrouter.ai trên trình duyệt) và BASE_URL trong file .env.")

    def _parse(self, resp: requests.Response, model: str, seconds: float) -> LLMResponse:
        status = resp.status_code
        if status == 429 or status >= 500:
            raise _RetryableError(f"Máy chủ trả mã {status}{self._detail(resp)}.",
                                  _parse_retry_after(resp.headers.get("Retry-After")))
        if status == 401:
            raise FatalAPIError(401, MSG_401)
        if status == 402:
            raise FatalAPIError(402, MSG_402)
        if status == 404:
            prov = f" hoặc nhà cung cấp '{self.provider}' không phục vụ mô hình này" \
                if self.provider else ""
            return LLMResponse("", None, None, seconds, error=(
                f"Không tìm thấy mô hình '{model}'{prov} (mã 404){self._detail(resp)}. "
                "Kiểm tra MODEL_SMALL, MODEL_LARGE và PROVIDER trong file .env."))
        if status >= 400:
            return LLMResponse("", None, None, seconds,
                               error=f"Máy chủ trả lỗi mã {status}{self._detail(resp)}.")
        try:
            data = resp.json()
        except ValueError:
            return LLMResponse("", None, None, seconds,
                               error="Phản hồi của máy chủ không đúng định dạng OpenAI.")
        if isinstance(data, dict) and data.get("error"):
            return LLMResponse("", None, None, seconds,
                               error=f"Máy chủ báo lỗi{self._detail(resp)}.")
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return LLMResponse("", None, None, seconds,
                               error="Phản hồi của máy chủ không đúng định dạng OpenAI.")
        usage = data.get("usage") or {}
        provider = data.get("provider")
        return LLMResponse(
            text=text or "",
            prompt_tokens=_int_or_none(usage.get("prompt_tokens")),
            completion_tokens=_int_or_none(usage.get("completion_tokens")),
            seconds=seconds,
            cost_usd=_float_or_none(usage.get("cost")),
            provider=provider if isinstance(provider, str) and provider else None,
        )

    def _detail(self, resp: requests.Response) -> str:
        return _detail(resp, self._api_key)

    def check_connection(self) -> tuple[bool, str]:
        """Kiểm tra mạng và khóa (dùng cho thanh trạng thái). Không tốn tiền."""
        if not self._api_key:
            return False, MSG_MISSING_KEY
        try:
            resp = self.session.get(f"{self.base_url}/key", headers=self._headers(),
                                    timeout=10)
        except requests.exceptions.ConnectionError:
            return False, self._connection_message()
        except requests.exceptions.RequestException as exc:
            return False, f"Lỗi khi kết nối: {type(exc).__name__}."
        if resp.status_code == 401:
            return False, MSG_401
        if resp.status_code == 402:
            return False, MSG_402
        if resp.status_code >= 400:
            return False, f"Máy chủ trả lỗi mã {resp.status_code}."
        return True, f"Đã kết nối tới {self.host}, khóa hợp lệ."


def _detail(resp: requests.Response, secret: str = "") -> str:
    """Trích thông báo lỗi ngắn từ thân phản hồi, nếu có; che khóa nếu bị nhắc lại."""
    try:
        data = resp.json()
    except ValueError:
        return ""
    msg = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
        elif isinstance(err, str):
            msg = err
    if not msg:
        return ""
    msg = str(msg)
    if secret:
        msg = msg.replace(secret, "<khóa đã ẩn>")
    return f": {msg[:200]}"


def _parse_retry_after(value: str | None) -> float | None:
    """Retry-After có thể là số giây hoặc một mốc thời gian HTTP."""
    if not value:
        return None
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    return max(0.0, when.timestamp() - time.time())


def _int_or_none(value) -> int | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) else None


def _float_or_none(value) -> float | None:
    if isinstance(value, bool):
        return None
    return float(value) if isinstance(value, (int, float)) else None


class FakeClient:
    """Client giả lập, CHỈ dùng trong kiểm thử.

    Mọi kết quả sinh từ client này phải được đánh dấu `"simulated": true`
    và giao diện phải hiện cảnh báo "DỮ LIỆU GIẢ LẬP".
    """

    simulated = True

    def __init__(self, responder: Callable[[str, str, str], str] | None = None,
                 prompt_tokens: int | None = None,
                 completion_tokens: int | None = None):
        self.responder = responder or _default_fake_responder
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[dict] = []

    def chat(self, model: str, system: str, user: str,
             temperature: float = 0.0) -> LLMResponse:
        self.calls.append({"model": model, "system": system, "user": user,
                           "temperature": temperature})
        try:
            text = self.responder(model, system, user)
        except FatalAPIError:
            raise  # để test được việc dừng lượt
        except Exception as exc:  # responder dùng để giả lập lỗi thường trong test
            return LLMResponse("", None, None, 0.0, error=f"FakeClient: {exc}")
        return LLMResponse(text, self.prompt_tokens, self.completion_tokens, 0.0)

    def check_connection(self) -> tuple[bool, str]:
        return True, "FakeClient (DỮ LIỆU GIẢ LẬP)."


def _default_fake_responder(model: str, system: str, user: str) -> str:
    if "JSON" in system:
        return '{"diem": 50, "nen_tuyen": false, "ly_do": "Giả lập."}'
    return "Tôi không có thông tin về điều này."


def main(argv: list[str]) -> int:
    """Gọi thử mỗi mô hình một câu (hoặc một mô hình, nếu có --model)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except AttributeError:
            pass

    args = list(argv)
    cfg = load_config()
    models = [cfg.model_small, cfg.model_large]
    if "--model" in args:
        i = args.index("--model")
        if i + 1 >= len(args):
            print("Thiếu tên mô hình sau --model.", file=sys.stderr)
            return 2
        models = [args[i + 1]]
        del args[i:i + 2]
    question = " ".join(args) or "Thủ đô của Úc là thành phố nào?"

    client = LLMClient.from_config(cfg)
    print(f"Máy chủ: {client.host} | Nhà cung cấp yêu cầu: {cfg.provider or '(không cố định)'}")
    print(f"Câu hỏi: {question}\n", flush=True)
    status = 0
    for model in models:
        print(f"--- {model} (temperature=0) ---", flush=True)
        try:
            resp = client.chat(model, "Bạn là trợ lý hỏi đáp. Trả lời bằng tiếng Việt, tối đa 4 câu.",
                               question, temperature=0.0)
        except FatalAPIError as exc:
            print(f"LỖI (dừng): {exc.message}", file=sys.stderr, flush=True)
            return 1
        if resp.error:
            print(f"LỖI: {resp.error}\n", file=sys.stderr, flush=True)
            status = 1
            continue
        cost = f"{resp.cost_usd:.8f} USD" if resp.cost_usd is not None else "không có dữ liệu"
        match = ""
        if cfg.provider:
            match = " (đúng)" if same_provider(cfg.provider, resp.provider) else " (KHÁC yêu cầu)"
        print(f"Trả lời: {resp.text.strip()}")
        print(f"Thời gian: {resp.seconds:.2f} giây (gồm độ trễ mạng và máy chủ)")
        print(f"Nhà cung cấp: {resp.provider or 'không có dữ liệu'}{match}")
        print(f"Token vào/ra: {resp.prompt_tokens}/{resp.completion_tokens} | Chi phí: {cost}\n",
              flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
