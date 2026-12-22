import io
import json
import unittest
from collections import deque
from dataclasses import dataclass
from email.message import Message as Headers
from typing import Any
from unittest.mock import patch
from urllib.request import (
    BaseHandler,
    HTTPDefaultErrorHandler,
    HTTPErrorProcessor,
    OpenerDirector,
    Request,
)
from urllib.response import addinfourl

from burchometr.__main__ import main
from burchometr.bot import Bot
from burchometr.config import ConfigError, GroupPolicy, load_settings
from burchometr.replies import IMAGINARY_REPLIES, grumble
from burchometr.telegram import NoRedirect, TelegramAPI, TelegramError

TOKEN = "0:" + "fake-only"
GROUP = -1001234567890
OTHER = -1001234567891


@dataclass
class Response:
    method: str
    result: object = None
    status: int = 200
    retry_after: int | None = None
    raw_body: bytes | None = None
    network_error: bool = False


class FakeHTTPResponse(addinfourl):
    msg = "Fake Telegram HTTP response"


class FakeTelegram(BaseHandler):
    def __init__(self, *responses: Response) -> None:
        super().__init__()
        self.responses = deque(responses)
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def https_open(self, request: Request) -> FakeHTTPResponse:
        endpoint = f"https://api.telegram.org/bot{TOKEN}/"
        assert request.full_url.startswith(endpoint)
        method = request.full_url.removeprefix(endpoint)
        assert request.get_method() == "POST"
        assert request.get_header("Content-type") == "application/json"
        assert request.timeout == (35 if method == "getUpdates" else 10)
        assert isinstance(request.data, bytes)
        self.requests.append((method, json.loads(request.data)))
        assert self.responses, f"Unexpected request to {method}"
        response = self.responses.popleft()
        assert method == response.method
        if response.network_error:
            raise TimeoutError("synthetic transport error")

        payload: dict[str, object] = {"ok": True, "result": response.result}
        if response.status >= 400:
            payload = {
                "ok": False,
                "error_code": response.status,
                "description": "synthetic raw API text " + TOKEN,
            }
        if response.retry_after is not None:
            payload["parameters"] = {"retry_after": response.retry_after}
        body = (
            response.raw_body
            if response.raw_body is not None
            else json.dumps(payload).encode()
        )
        headers = Headers()
        if response.status == 302:
            headers["Location"] = "https://example.invalid/"
        return FakeHTTPResponse(
            io.BytesIO(body), headers, request.full_url, response.status
        )

    def api(self) -> TelegramAPI:
        opener = OpenerDirector()
        opener.add_handler(self)
        opener.add_handler(HTTPErrorProcessor())
        opener.add_handler(HTTPDefaultErrorHandler())
        opener.add_handler(NoRedirect())
        return TelegramAPI(TOKEN, opener=opener)

    @property
    def sends(self) -> list[dict[str, Any]]:
        return [payload for method, payload in self.requests if method == "sendMessage"]


def update(
    update_id: int,
    text: str | None,
    *,
    group: int = GROUP,
    chat_type: str = "supergroup",
    message_id: int | None = None,
    sender_bot: bool = False,
    sender: dict[str, object] | None = None,
    **fields: object,
) -> dict[str, Any]:
    return {
        "update_id": update_id,
        "message": {
            "chat": {"id": group, "type": chat_type},
            "from": (
                {"id": 71, "is_bot": sender_bot, "first_name": "Test sender"}
                if sender is None
                else sender
            ),
            "date": 1_767_225_600,
            "message_id": message_id if message_id is not None else update_id,
            "text": text,
            **fields,
        },
    }


class PollingTests(unittest.TestCase):
    def test_dispatch_through_polling_and_http(self) -> None:
        """Check automatic replies, a repeated draw and commands in one batch."""
        api_server = FakeTelegram(
            Response(
                "getUpdates",
                [
                    update(11, "Готово на 42 %", group=OTHER),
                    update(12, "Готово на 27 %"),
                    update(13, "Опять сломалось после 36 %"),
                    update(13, "Опять сломалось после 36 %"),
                    update(14, "Опять сломалось после 36 %", message_id=13),
                    update(15, "/grumble@another_bot"),
                    update(
                        16,
                        "/grumble@BURCHOMETR_BOT",
                        is_topic_message=True,
                        message_thread_id=7,
                    ),
                    update(17, "/grumble", group=-999),
                    update(18, "/grumble", chat_type="private"),
                    update(19, "/grumble", sender_bot=True),
                    update(20, "/grumble"),
                ],
            ),
            *(Response("sendMessage", {}) for _ in range(4)),
            Response("getUpdates", []),
            Response("getUpdates", status=409),
        )
        draws = iter([0.1, 0.1, 0.1])
        bot = Bot(
            api_server.api(),
            {
                GROUP: GroupPolicy(cooldown_seconds=0),
                OTHER: GroupPolicy(0.2, 0.3, cooldown_seconds=0),
            },
            "burchometr_bot",
            draw=lambda: next(draws),
        )
        with self.assertRaises(TelegramError) as error:
            bot.run()
        self.assertEqual(error.exception.code, 409)
        self.assertEqual(
            [
                request
                for method, request in api_server.requests
                if method == "getUpdates"
            ],
            [
                {"timeout": 25, "allowed_updates": ["message"]},
                {"timeout": 25, "allowed_updates": ["message"], "offset": 21},
                {"timeout": 25, "allowed_updates": ["message"]},
            ],
        )
        sends = api_server.sends
        self.assertEqual(
            [sent["reply_parameters"]["message_id"] for sent in sends], [11, 13, 16, 20]
        )
        self.assertEqual(
            [sent["chat_id"] for sent in sends], [OTHER, GROUP, GROUP, GROUP]
        )
        self.assertIn("42 %", sends[0]["text"])
        self.assertIn("36 %", sends[1]["text"])
        self.assertIn(sends[2]["text"], IMAGINARY_REPLIES)
        self.assertEqual(sends[2]["message_thread_id"], 7)
        self.assertNotIn("message_thread_id", sends[3])
        self.assertFalse(api_server.responses)

    def test_cooldown_and_sliding_limit_are_independent_per_group(self) -> None:
        api_server = FakeTelegram(*(Response("sendMessage", {}) for _ in range(4)))
        now = 0.0
        bot = Bot(
            api_server.api(),
            {
                GROUP: GroupPolicy(
                    cooldown_seconds=5, window_seconds=20, max_replies=2
                ),
                OTHER: GroupPolicy(
                    cooldown_seconds=5, window_seconds=20, max_replies=2
                ),
            },
            "burchometr_bot",
            clock=lambda: now,
            draw=lambda: self.fail("Commands must bypass the draw"),
        )
        for moment, update_id, group in [
            (0, 1, GROUP),
            (4, 2, GROUP),
            (4, 3, OTHER),
            (5, 4, GROUP),
            (19, 5, GROUP),
            (20, 6, GROUP),
            (25, 2, GROUP),
        ]:
            now = moment
            bot.handle(update(update_id, "/grumble", group=group))
        self.assertEqual(
            [sent["reply_parameters"]["message_id"] for sent in api_server.sends],
            [1, 3, 4, 6],
        )

    def test_poll_retries_back_off_and_keep_unconfirmed_offset(self) -> None:
        api_server = FakeTelegram(
            Response("getUpdates", [update(100, "/grumble", group=OTHER)]),
            Response("getUpdates", network_error=True),
            Response("getUpdates", status=500),
            Response("getUpdates", status=429, retry_after=6),
            Response("getUpdates", []),
            Response("getUpdates", status=409),
        )
        waits: list[float] = []
        bot = Bot(
            api_server.api(),
            {GROUP: GroupPolicy()},
            "burchometr_bot",
            wait=waits.append,
        )
        with (
            self.assertLogs("burchometr", "WARNING") as logs,
            self.assertRaises(TelegramError),
        ):
            bot.run()
        self.assertEqual(waits, [1, 2, 6])
        self.assertEqual(
            [body.get("offset") for _, body in api_server.requests],
            [None, 101, 101, 101, 101, None],
        )
        self.assertNotIn(TOKEN, str(logs.output))

    def test_send_429_retries_once_and_waits_after_second_rejection(self) -> None:
        api_server = FakeTelegram(
            Response("sendMessage", status=429, retry_after=7),
            Response("sendMessage", status=429, retry_after=9),
        )
        waits: list[float] = []
        bot = Bot(
            api_server.api(),
            {GROUP: GroupPolicy()},
            "burchometr_bot",
            wait=waits.append,
        )
        with self.assertLogs("burchometr", "WARNING"):
            bot.handle(update(1, "/grumble"))
        bot.handle(update(1, "/grumble"))
        bot.handle(update(2, "/grumble"))
        self.assertEqual(waits, [7, 9])
        self.assertEqual(len(api_server.sends), 2)
        self.assertEqual(api_server.sends[0], api_server.sends[1])

    def test_ambiguous_send_is_never_repeated(self) -> None:
        for response in (
            Response("sendMessage", network_error=True),
            Response("sendMessage", status=502),
            Response("sendMessage", raw_body=b"malformed response"),
        ):
            with self.subTest(response=response):
                api_server = FakeTelegram(response)
                bot = Bot(api_server.api(), {GROUP: GroupPolicy()}, "burchometr_bot")
                with self.assertLogs("burchometr", "WARNING") as logs:
                    bot.handle(update(1, "/grumble"))
                bot.handle(update(2, "/grumble", message_id=1))
                bot.handle(update(3, "/grumble"))
                self.assertEqual(len(api_server.sends), 1)
                self.assertNotIn(TOKEN, str(logs.output))
                self.assertNotIn("raw API", str(logs.output))

    def test_redirect_is_not_followed(self) -> None:
        api_server = FakeTelegram(Response("getMe", status=302))
        with self.assertRaises(TelegramError) as error:
            api_server.api().get_username()
        self.assertEqual(error.exception.code, 302)
        self.assertEqual(len(api_server.requests), 1)

    def test_content_filters_and_caption(self) -> None:
        api_server = FakeTelegram(Response("sendMessage", {}))
        bot = Bot(
            api_server.api(),
            {GROUP: GroupPolicy(1, 1)},
            "burchometr_bot",
            draw=lambda: 0.5,
        )
        bot.handle(update(1, "Не работает /grumble@another_bot"))
        bot.handle(update(2, "/start@burchometr_bot"))
        bot.handle(update(3, "/grumble", sender_chat={"id": GROUP}))
        bot.handle({"update_id": 4, "edited_message": update(4, "/grumble")["message"]})
        bot.handle(update(5, None, caption="Опять сломалось через 51 мс"))
        self.assertIn("51 мс", api_server.sends[0]["text"])


class ReplyTests(unittest.TestCase):
    def test_uses_number_and_known_unit(self) -> None:
        self.assertIn("17", grumble("Нашлось 17 задач.", []))
        self.assertIn("0,25 сек", grumble("Два раза по 0,25 сек.", []))
        self.assertIn("85 %", grumble("p95 и 85%", []))

    def test_sensitive_values_are_ignored(self) -> None:
        for text in (
            "+7 (921) 555-12-34",
            "(921)555-12-34",
            "8 921 555 12 34",
            "ticket 123456789012345",
            "ticket 1234-5678-90",
            "https://example.invalid/89?log=54",
            "example.invalid/?p=4",
            "test3@example.invalid",
            "🫖 98 и всё",
        ):
            with self.subTest(text=text):
                ranges = [(3, 2)] if text.startswith("🫖") else []
                self.assertIn(grumble(text, ranges), IMAGINARY_REPLIES)
        self.assertIn("13 %", grumble("https://example.invalid/91 и 13 %", []))


class ConfigAndCliTests(unittest.TestCase):
    def test_defaults_and_per_group_override(self) -> None:
        config = load_settings(
            {
                "TELEGRAM_BOT_TOKEN": TOKEN,
                "BURCHOMETR_GROUPS": json.dumps({GROUP: {}, OTHER: {"max_replies": 2}}),
            }
        )
        self.assertEqual(
            config.groups, {GROUP: GroupPolicy(), OTHER: GroupPolicy(max_replies=2)}
        )
        self.assertNotIn(TOKEN, repr(config))

    def test_invalid_configuration_fails_safely(self) -> None:
        for groups in (
            "invalid",
            '["abc"]',
            '{"01": {}}',
            '{"-1": [], "-2": {}}',
            '{"-1": {"cooldown_seconds": -1}}',
            '{"-1": {"max_replies": true}}',
            '{"-1": {"window_seconds": 0}}',
            '{"-1": {"normal_probability": NaN}}',
            '{"-1": {"normal_probability": 0.9}}',
            '{"-1": {"unhappy_probability": Infinity}}',
            '{"-1": {"max_replies": 1, "max_replies": 2}}',
            '{"-1": {}, "-1": {}}',
            '{"-1": {"unknown_field": 5}}',
        ):
            with self.subTest(groups=groups), self.assertRaises(ConfigError) as error:
                load_settings(
                    {"TELEGRAM_BOT_TOKEN": TOKEN, "BURCHOMETR_GROUPS": groups}
                )
            self.assertNotIn(TOKEN, str(error.exception))
        with self.assertRaises(ConfigError):
            load_settings({})
        with self.assertRaises(ConfigError) as error:
            load_settings({"TELEGRAM_BOT_TOKEN": TOKEN, "BURCHOMETR_LOG_LEVEL": TOKEN})
        self.assertIn("BURCHOMETR_LOG_LEVEL", str(error.exception))
        self.assertNotIn(TOKEN, str(error.exception))

    def test_empty_allowlist_never_opens_transport(self) -> None:
        with (
            patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": TOKEN}, clear=True),
            patch("burchometr.__main__.TelegramAPI") as transport,
            self.assertLogs("burchometr", "ERROR"),
        ):
            self.assertEqual(main([]), 2)
        transport.assert_not_called()

    def test_webhook_stops_startup_without_mutating_telegram(self) -> None:
        api_server = FakeTelegram(
            Response("getMe", {"username": "burchometr_bot"}),
            Response(
                "getWebhookInfo", {"url": "https://example.invalid/synthetic-secret"}
            ),
        )
        with (
            patch.dict(
                "os.environ",
                {
                    "TELEGRAM_BOT_TOKEN": TOKEN,
                    "BURCHOMETR_GROUPS": f'{{"{GROUP}": {{}}}}',
                },
                clear=True,
            ),
            patch("burchometr.__main__.TelegramAPI", return_value=api_server.api()),
            self.assertLogs("burchometr", "ERROR") as logs,
        ):
            self.assertEqual(main([]), 1)
        self.assertFalse(api_server.responses)
        self.assertIn("webhook", str(logs.output))
        self.assertNotIn("synthetic-secret", str(logs.output))

    def test_normal_cli_uses_username_from_telegram_and_reports_polling_conflict(
        self,
    ) -> None:
        api_server = FakeTelegram(
            Response("getMe", {"username": "different_bot"}),
            Response("getWebhookInfo", {"url": ""}),
            Response(
                "getUpdates",
                [
                    update(1, "/grumble@burchometr_bot"),
                    update(2, "/grumble@different_bot"),
                ],
            ),
            Response("sendMessage", {}),
            Response("getUpdates", status=409),
        )
        with (
            patch.dict(
                "os.environ",
                {
                    "TELEGRAM_BOT_TOKEN": TOKEN,
                    "BURCHOMETR_GROUPS": json.dumps({GROUP: {}}),
                },
                clear=True,
            ),
            patch("burchometr.__main__.TelegramAPI", return_value=api_server.api()),
            self.assertLogs("burchometr", "INFO") as logs,
        ):
            self.assertEqual(main([]), 1)
        self.assertIn("второй процесс", str(logs.output))
        self.assertNotIn(TOKEN, str(logs.output))
        sends = api_server.sends
        self.assertEqual(len(sends), 1)
        self.assertEqual(sends[0]["reply_parameters"], {"message_id": 2})
        self.assertEqual(api_server.requests[-1][1]["offset"], 3)

    def test_discovery_only_prints_id_of_group_with_addressed_marker(self) -> None:
        marker = "smoke-test-code"
        api_server = FakeTelegram(
            Response("getMe", {"username": "burchometr_bot"}),
            Response("getWebhookInfo", {"url": ""}),
            Response(
                "getUpdates",
                [
                    update(1, f"/grumble@burchometr_bot {marker}", chat_type="private"),
                    update(2, f"/grumble@burchometr_bot {marker}", sender_bot=True),
                    update(3, f"/grumble@other_bot {marker}", group=OTHER),
                    update(4, "/grumble@burchometr_bot wrong-code", group=OTHER),
                    update(5, f"/grumble@burchometr_bot {marker}"),
                ],
            ),
        )
        with (
            patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": TOKEN}, clear=True),
            patch("burchometr.__main__.TelegramAPI", return_value=api_server.api()),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            self.assertEqual(main(["--discover-chat-id", marker]), 0)
        self.assertEqual(stdout.getvalue(), f"{GROUP}\n")
        self.assertFalse(api_server.sends)


if __name__ == "__main__":
    unittest.main()
