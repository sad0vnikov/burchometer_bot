import json
import re
from http.client import HTTPException, HTTPMessage
from typing import IO, Any
from urllib.error import HTTPError
from urllib.request import (
    HTTPRedirectHandler,
    OpenerDirector,
    ProxyHandler,
    Request,
    build_opener,
)

POLL_TIMEOUT = 25
REQUEST_TIMEOUT = 10
MAX_RESPONSE_BYTES = 4 * 1024 * 1024


class TelegramError(Exception):
    """Only locally defined messages and validated Telegram status codes."""

    def __init__(
        self,
        method: str,
        reason: str,
        code: int | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(f"{method}: {reason}")
        self.code = code
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return self.code is None or self.code in (408, 429) or self.code >= 500


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> None:
        return None


class TelegramAPI:
    def __init__(self, token: str, *, opener: OpenerDirector | None = None) -> None:
        self._url = f"https://api.telegram.org/bot{token}/"
        self._opener = opener or build_opener(ProxyHandler({}), NoRedirect())

    def _call(self, method: str, payload: dict[str, object], timeout: int) -> object:
        request = Request(
            self._url + method,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=timeout) as response:
                status = response.status
                body = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            status = error.code
            try:
                with error:
                    body = error.read(MAX_RESPONSE_BYTES + 1)
            except (OSError, HTTPException, ValueError):
                body = b""
        except (OSError, HTTPException, ValueError):
            raise TelegramError(
                method, "сбой соединения или превышен тайм-аут"
            ) from None

        packet = None
        if len(body) <= MAX_RESPONSE_BYTES:
            try:
                packet = json.loads(body)
            except (ValueError, RecursionError):
                pass
        if isinstance(packet, dict):
            if status == 200 and packet.get("ok") is True and "result" in packet:
                return packet["result"]
            api_code = packet.get("error_code")
            if status == 200 and packet.get("ok") is False and type(api_code) is int:
                if 400 <= api_code <= 599:
                    status = api_code
        if status != 200:
            retry_after = None
            if status == 429 and isinstance(packet, dict):
                parameters = packet.get("parameters")
                if isinstance(parameters, dict):
                    delay = parameters.get("retry_after")
                    if type(delay) is int and delay > 0:
                        retry_after = delay
            raise TelegramError(
                method, f"Telegram вернул код {status}", status, retry_after
            )
        raise TelegramError(method, "некорректный ответ Telegram")

    def get_identity(self) -> tuple[str, int | None]:
        result = self._call("getMe", {}, REQUEST_TIMEOUT)
        if isinstance(result, dict):
            username = result.get("username")
            if isinstance(username, str) and re.fullmatch(
                r"[a-zA-Z0-9_]{1,32}", username
            ):
                bot_id = result.get("id")
                return username, bot_id if type(bot_id) is int and bot_id > 0 else None
        raise TelegramError("getMe", "в ответе Telegram нет имени бота")

    def get_username(self) -> str:
        return self.get_identity()[0]

    def webhook_is_set(self) -> bool:
        result = self._call("getWebhookInfo", {}, REQUEST_TIMEOUT)
        if isinstance(result, dict):
            url = result.get("url")
            if isinstance(url, str):
                return bool(url)
        raise TelegramError("getWebhookInfo", "в ответе Telegram нет состояния webhook")

    def get_updates(self, offset: int | None) -> list[dict[str, Any]]:
        payload: dict[str, object] = {
            "allowed_updates": ["message"],
            "timeout": POLL_TIMEOUT,
        }
        if offset is not None:
            payload["offset"] = offset
        updates = self._call("getUpdates", payload, POLL_TIMEOUT + REQUEST_TIMEOUT)
        if not isinstance(updates, list) or any(
            not isinstance(update, dict) or type(update.get("update_id")) is not int
            for update in updates
        ):
            raise TelegramError("getUpdates", "некорректный список обновлений Telegram")
        return updates

    def send_reply(
        self, chat_id: int, message_id: int, text: str, thread_id: int | None
    ) -> int | None:
        payload: dict[str, object] = {
            "chat_id": chat_id,
            "text": text,
            "reply_parameters": {"message_id": message_id},
        }
        if thread_id is not None:
            payload["message_thread_id"] = thread_id
        result = self._call("sendMessage", payload, REQUEST_TIMEOUT)
        if isinstance(result, dict):
            sent_id = result.get("message_id")
            if type(sent_id) is int and sent_id > 0:
                return sent_id
        return None
