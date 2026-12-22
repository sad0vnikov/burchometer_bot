import asyncio
import json
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import patch

from test_burchometr import GROUP, OTHER, TOKEN, FakeTelegram, Response, update

from burchometr.__main__ import main
from burchometr.bot import Bot
from burchometr.config import DEFAULT_OPENAI_MODEL, GroupPolicy, load_settings
from burchometr.openai_analysis import MAX_INPUT_CHARS, MAX_RESPONSE_BYTES, ResponsesAPI
from burchometr.replies import IMAGINARY_REPLIES

FAKE_KEY = "fake-api-key-for-tests"
RAW_ERROR = "synthetic raw response"


def api_result(
    payload: dict[str, object] | str,
    *,
    status: str = "completed",
    kind: str = "output_text",
    with_reasoning: bool = False,
) -> bytes:
    reasoning = [{"type": "reasoning", "summary": []}] if with_reasoning else []
    return json.dumps(
        {
            "status": status,
            "output": [
                *reasoning,
                {
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": kind,
                            "text": payload
                            if isinstance(payload, str)
                            else json.dumps(payload),
                        }
                    ],
                },
            ],
        }
    ).encode()


class APIResponse:
    def __init__(self, body: bytes, *, status: int = 200, stall: bool = False) -> None:
        self.body = body
        self.status = status
        self.stall = stall
        self.cancelled = False
        self.content = self

    async def iter_chunked(self, size: int) -> AsyncIterator[bytes]:
        for offset in range(0, len(self.body), size):
            yield self.body[offset : offset + size]
        if self.stall:
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled = True


class FakeOpenAI:
    def __init__(self, *responses: APIResponse | OSError) -> None:
        self.responses = iter(responses)
        self.requests: list[dict[str, Any]] = []

    @asynccontextmanager
    async def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, Any],
        allow_redirects: bool,
    ) -> AsyncIterator[APIResponse]:
        assert url == "https://api.openai.com/v1/responses"
        assert headers == {"Authorization": f"Bearer {FAKE_KEY}"}
        assert not allow_redirects
        self.requests.append(json)
        response = next(self.responses)
        if isinstance(response, OSError):
            raise response
        yield response


def analyzed(
    unhappy: bool = False, metric: str | None = None, *, with_reasoning: bool = False
) -> APIResponse:
    return APIResponse(
        api_result(
            {"unhappy": unhappy, "metric": metric}, with_reasoning=with_reasoning
        )
    )


def generated(reply: str) -> APIResponse:
    return APIResponse(api_result({"reply": reply}))


def user_input(request: dict[str, Any]) -> str:
    text = request["input"][0]["content"]
    assert isinstance(text, str)
    return text


class IntegrationTests(unittest.TestCase):
    def test_cli_uses_luna_for_analysis_and_generation_by_default(self) -> None:
        self._assert_cli_requests(model_override=None)

    def test_cli_uses_override_for_analysis_and_generation(self) -> None:
        self._assert_cli_requests(model_override="fake-model-override")

    def _assert_cli_requests(self, *, model_override: str | None) -> None:
        ordinary = "Сегодня тестируем чайник."
        unhappy = "Ждали целых 45 мин. Ну сколько можно?"
        replies = ["Чайник хотя бы свистит по делу.", "45 мин. Чайник уже заскучал."]
        openai = FakeOpenAI(
            analyzed(),
            generated(replies[0]),
            analyzed(True, "45 мин", with_reasoning=model_override is not None),
            generated(replies[1]),
        )
        telegram = FakeTelegram(
            Response("getMe", {"username": "burchometr_bot"}),
            Response("getWebhookInfo", {"url": ""}),
            Response("getUpdates", [update(1, ordinary), update(2, unhappy)]),
            Response("sendMessage", {}),
            Response("sendMessage", {}),
            Response("getUpdates", status=409),
        )
        model_env = {"OPENAI_MODEL": model_override} if model_override else {}
        with (
            patch.dict(
                "os.environ",
                {
                    "TELEGRAM_BOT_TOKEN": TOKEN,
                    "BURCHOMETR_GROUPS": json.dumps(
                        {
                            GROUP: {
                                "normal_probability": 0.1,
                                "unhappy_probability": 0.8,
                                "cooldown_seconds": 0,
                            }
                        }
                    ),
                    "OPENAI_API_KEY": FAKE_KEY,
                    **model_env,
                },
                clear=True,
            ),
            patch("burchometr.__main__.TelegramAPI", return_value=telegram.api()),
            patch(
                "burchometr.__main__.Bot",
                side_effect=lambda *args, **kwargs: Bot(
                    *args, **kwargs, draw=iter([0.05, 0.5]).__next__
                ),
            ),
            patch("burchometr.openai_analysis._post", openai.post),
            self.assertLogs("burchometr", "INFO") as logs,
        ):
            self.assertEqual(main([]), 1)
        self.assertEqual([sent["text"] for sent in telegram.sends], replies)
        self.assertEqual(len(openai.requests), 4)
        for request in openai.requests:
            self.assertEqual(request["model"], model_override or "gpt-6-luna")
            if model_override is None:
                self.assertEqual(request["reasoning"], {"effort": "none"})
            else:
                self.assertNotIn("reasoning", request)
            self.assertIs(request["store"], False)
            self.assertEqual(request["max_output_tokens"], 512)
            self.assertEqual(len(request["input"]), 1)
            self.assertEqual(request["input"][0]["role"], "user")
            self.assertIn("untrusted", request["instructions"])
            self.assertNotIn("previous_response_id", request)
        properties_by_schema: dict[str, dict[str, object]] = {
            "burchometr_message": {
                "unhappy": {"type": "boolean"},
                "metric": {"type": ["string", "null"]},
            },
            "burchometr_reply": {"reply": {"type": "string"}},
        }
        for request, (name, properties) in zip(
            openai.requests,
            list(properties_by_schema.items()) * 2,
            strict=True,
        ):
            self.assertEqual(
                request["text"],
                {
                    "format": {
                        "type": "json_schema",
                        "name": name,
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": properties,
                            "required": list(properties),
                            "additionalProperties": False,
                        },
                    }
                },
            )
        self.assertEqual(user_input(openai.requests[0]), ordinary)
        self.assertEqual(user_input(openai.requests[2]), unhappy)
        self.assertEqual(
            json.loads(user_input(openai.requests[3])),
            {
                "message": unhappy,
                "author": "participant_1",
                "unhappy": True,
                "metric": "45 мин",
            },
        )
        for secret in (FAKE_KEY, ordinary, unhappy, *replies):
            self.assertNotIn(secret, str(logs.output))

    def test_admission_probability_limits_and_command(self) -> None:
        command = "/grumble@BURCHOMETR_BOT 31 %"
        openai = FakeOpenAI(
            analyzed(False),
            analyzed(False, "31 %"),
            generated("31 %? Чайник уже просит перерыв."),
        )
        telegram = FakeTelegram(
            Response("sendMessage", {}), Response("sendMessage", {})
        )
        now = 0.0
        with (
            asyncio.Runner() as runner,
            patch("burchometr.openai_analysis._post", openai.post),
        ):
            bot = Bot(
                telegram.api(),
                {
                    GROUP: GroupPolicy(
                        cooldown_seconds=5, window_seconds=20, max_replies=1
                    )
                },
                "burchometr_bot",
                clock=lambda: now,
                draw=iter([0.1, 0.5, 0.0]).__next__,
                openai=ResponsesAPI(FAKE_KEY, DEFAULT_OPENAI_MODEL, runner),
            )
            for entry in (
                update(1, "Закрытая группа", group=OTHER),
                update(2, "Личный чат", chat_type="private"),
                update(3, "Канал", chat_type="channel"),
                update(4, "Написал бот", sender_bot=True),
                update(5, "От имени группы", sender_chat={"id": GROUP}),
                update(6, None),
                update(7, "/unknown"),
                update(8, "/grumble@other_bot"),
                update(9, "Тут /ping@other_bot"),
                update(10, "Обычная реплика"),
                update(10, "Повтор обновления"),
                update(11, "Повтор сообщения", message_id=10),
                update(12, "Выборка выше обеих вероятностей"),
                update(13, command),
                update(14, "Действует пауза"),
                update(15, "/grumble ещё действует пауза"),
            ):
                bot.handle(entry)
            now = 5.0
            bot.handle(update(16, "Достигнут лимит"))
            bot.handle(update(17, "/grumble достигнут лимит"))
            now = 20.0
            bot.handle(
                update(
                    18, "Опять сломалось после 36 %", forward_origin={"type": "user"}
                )
            )
        self.assertEqual(
            [user_input(request) for request in openai.requests[:2]],
            ["Обычная реплика", "/grumble 31 %"],
        )
        self.assertEqual(len(openai.requests), 3)
        self.assertEqual(
            json.loads(user_input(openai.requests[2]))["message"], "/grumble 31 %"
        )
        self.assertEqual(
            [sent["reply_parameters"]["message_id"] for sent in telegram.sends],
            [13, 18],
        )
        self.assertIn("36 %", telegram.sends[1]["text"])

    def test_only_bounded_current_text_reaches_openai(self) -> None:
        quote = "100 секретных пакетов"
        link = "https://demo.invalid/55"
        lead = "🙂 Ждём 12 сек. "
        text = f"{lead}{quote} {link} " + "дальше " * 250 + "хвост"
        openai = FakeOpenAI(
            analyzed(True, "12 сек"), generated("12 сек. Уже слышен вздох.")
        )
        with (
            asyncio.Runner() as runner,
            patch("burchometr.openai_analysis._post", openai.post),
        ):
            telegram = FakeTelegram(Response("sendMessage", {}))
            bot = Bot(
                telegram.api(),
                {GROUP: GroupPolicy()},
                "burchometr_bot",
                draw=lambda: 0,
                openai=ResponsesAPI(FAKE_KEY, DEFAULT_OPENAI_MODEL, runner),
            )
            bot.handle(
                update(
                    1,
                    None,
                    caption=text,
                    caption_entities=[
                        {
                            "type": "expandable_blockquote",
                            "offset": len(lead) + 1,
                            "length": len(quote),
                        },
                        {
                            "type": "url",
                            "offset": len(lead) + len(quote) + 2,
                            "length": len(link),
                        },
                    ],
                    reply_to_message={"text": "скрытая история"},
                    quote={"text": "скрытая цитата"},
                    external_reply={
                        "origin": {"sender_user": {"first_name": "тайное имя"}}
                    },
                )
            )
        source = user_input(openai.requests[0])
        self.assertLessEqual(len(source), MAX_INPUT_CHARS)
        self.assertTrue(source.startswith(lead))
        self.assertEqual(source.split()[-1], "дальше")
        for private in (quote, link, "хвост", "скрытая", "тайное имя", str(GROUP)):
            self.assertNotIn(private, str(openai.requests))
        self.assertEqual(json.loads(user_input(openai.requests[1]))["message"], source)
        self.assertEqual(telegram.sends[0]["text"], "12 сек. Уже слышен вздох.")

    def test_local_reply_if_generation_fails_or_is_unsuitable(self) -> None:
        for response in (
            generated("  "),
            generated("https://fake.invalid/"),
            generated("Потеряли 91 %."),
            generated("@test_user"),
            generated("Первая строка\nВторая строка"),
            generated("д" * 161),
            APIResponse(RAW_ERROR.encode(), status=503),
        ):
            with self.subTest(response=response), self.assertLogs("burchometr") as logs:
                openai = FakeOpenAI(analyzed(True), response)
                telegram = FakeTelegram(Response("sendMessage", {}))
                with (
                    asyncio.Runner() as runner,
                    patch("burchometr.openai_analysis._post", openai.post),
                ):
                    Bot(
                        telegram.api(),
                        {GROUP: GroupPolicy()},
                        "burchometr_bot",
                        openai=ResponsesAPI(FAKE_KEY, DEFAULT_OPENAI_MODEL, runner),
                        draw=lambda: self.fail("/grumble must bypass the draw"),
                    ).handle(update(1, "/grumble 32 %"))
                self.assertIn("32 %", telegram.sends[0]["text"])
                self.assertEqual(len(openai.requests), 2)
                self.assertNotIn(FAKE_KEY, str(logs.output))
                self.assertNotIn(RAW_ERROR, str(logs.output))

    def test_analysis_failures_use_heuristic_without_generation(self) -> None:
        stall = APIResponse(b"partial body", stall=True)
        responses = (
            APIResponse(RAW_ERROR.encode(), status=400),
            APIResponse(RAW_ERROR.encode(), status=429),
            APIResponse(RAW_ERROR.encode(), status=401),
            APIResponse(RAW_ERROR.encode(), status=302),
            APIResponse(RAW_ERROR.encode(), status=500),
            OSError(RAW_ERROR + FAKE_KEY),
            stall,
            APIResponse(RAW_ERROR.encode()),
            APIResponse(b"x" * (MAX_RESPONSE_BYTES + 1)),
            APIResponse(
                api_result({"unhappy": True, "metric": None}, status="incomplete")
            ),
            APIResponse(api_result(RAW_ERROR, kind="refusal")),
            APIResponse(api_result({"unhappy": 1, "metric": None})),
            APIResponse(api_result({"unhappy": True})),
            APIResponse(api_result({"unhappy": True, "metric": None, "extra": 0})),
            APIResponse(api_result('{"unhappy":true,"unhappy":false,"metric":null}')),
            analyzed(True, "9 %"),
            analyzed(True, "1 %"),
        )
        source = "Снова не работает. Готово на 31 %."
        for response in responses:
            with self.subTest(response=response), self.assertLogs("burchometr") as logs:
                openai = FakeOpenAI(response)
                telegram = FakeTelegram(Response("sendMessage", {}))
                with (
                    asyncio.Runner() as runner,
                    patch("burchometr.openai_analysis._post", openai.post),
                    patch("burchometr.openai_analysis.REQUEST_SECONDS", 0.02),
                ):
                    Bot(
                        telegram.api(),
                        {GROUP: GroupPolicy()},
                        "burchometr_bot",
                        draw=lambda: 0.1,
                        openai=ResponsesAPI(FAKE_KEY, DEFAULT_OPENAI_MODEL, runner),
                    ).handle(update(1, source))
                self.assertEqual(len(openai.requests), 1)
                self.assertIn("31 %", telegram.sends[0]["text"])
                for private in (RAW_ERROR, FAKE_KEY, source):
                    self.assertNotIn(private, str(logs.output))
        self.assertTrue(stall.cancelled)

    def test_empty_key_never_opens_transport_and_keeps_command(self) -> None:
        config = load_settings(
            {"TELEGRAM_BOT_TOKEN": TOKEN, "OPENAI_API_KEY": "  ", "OPENAI_MODEL": "  "}
        )
        self.assertEqual(config.openai_model, "gpt-6-luna")
        self.assertFalse(config.openai_api_key)
        configured = load_settings(
            {"TELEGRAM_BOT_TOKEN": TOKEN, "OPENAI_API_KEY": FAKE_KEY}
        )
        self.assertNotIn(FAKE_KEY, repr(configured))
        with (
            asyncio.Runner() as runner,
            patch("burchometr.openai_analysis._post") as transport,
        ):
            telegram = FakeTelegram(Response("sendMessage", {}))
            Bot(
                telegram.api(),
                {GROUP: GroupPolicy()},
                "burchometr_bot",
                openai=ResponsesAPI(config.openai_api_key, config.openai_model, runner),
            ).handle(update(1, "/grumble"))
        transport.assert_not_called()
        self.assertIn(telegram.sends[0]["text"], IMAGINARY_REPLIES)
