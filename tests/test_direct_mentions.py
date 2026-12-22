import asyncio
import json
import unittest
from typing import Any
from unittest.mock import patch

from test_burchometr import GROUP, OTHER, TOKEN, FakeTelegram, Response, update
from test_conversations import (
    BOT_ID,
    BOT_USERNAME,
    parent,
    sent,
)
from test_openai_analysis import FAKE_KEY, FakeOpenAI, analyzed, generated, user_input

from burchometr.__main__ import main
from burchometr.bot import DIRECT_WINDOW_SECONDS, Bot
from burchometr.config import DEFAULT_OPENAI_MODEL, GroupPolicy
from burchometr.openai_analysis import ResponsesAPI
from burchometr.replies import CONTEXT_LOST_REPLY


def entity(kind: str, prefix: str, value: str, **fields: str) -> dict[str, object]:
    return {
        "type": kind,
        "offset": len(prefix.encode("utf-16-le")) // 2,
        "length": len(value.encode("utf-16-le")) // 2,
        **fields,
    }


def mention_update(
    update_id: int,
    *,
    username: str = BOT_USERNAME,
    caption: bool = False,
    **fields: Any,
) -> dict[str, Any]:
    prefix, mention = "🚀 (", f"@{username.upper()}"
    text = f"{prefix}{mention}), задержка 17 мс."
    entities = [entity("mention", prefix, mention)]
    if caption:
        packet = update(
            update_id,
            None,
            caption=text,
            caption_entities=entities,
            photo=[
                {
                    "file_id": "test-photo",
                    "file_unique_id": "unique-photo",
                    "width": 32,
                    "height": 32,
                }
            ],
            **fields,
        )
        del packet["message"]["text"]
        return packet
    return update(update_id, text, entities=entities, **fields)


class DirectMentionTests(unittest.TestCase):
    def test_polling_routes_command_mentions_and_reply_using_get_me(self) -> None:
        actual_username = "rename_bot"
        mention = f"@{actual_username}"
        url = f"https://example.invalid/{mention}"
        command = f"/grumble{mention} очередь"
        packets = [
            update(
                1, command, entities=[entity("bot_command", "", command.split()[0])]
            ),
            mention_update(2, username=actual_username),
            mention_update(
                3,
                username=actual_username,
                reply_to_message=parent(101),
            ),
            mention_update(4, username=actual_username, caption=True),
            mention_update(5),  # Old username returned by a different getMe.
            mention_update(6, username=f"{actual_username}_other"),
            update(7, f"{mention}_other", entities=[entity("mention", "", mention)]),
            update(8, f"x{mention}", entities=[entity("mention", "x", mention)]),
            update(9, url, entities=[entity("url", "", url)]),
            update(10, mention),
            update(
                11,
                mention,
                entities=[
                    entity("text_link", "", mention, url=url),
                    entity("mention", "", mention),
                ],
            ),
            update(12, f"🚀 {mention}", entities=[entity("mention", "xx", mention)]),
            mention_update(13, username=actual_username, group=OTHER),
        ]
        telegram = FakeTelegram(
            Response(
                "getMe", {"id": BOT_ID, "is_bot": True, "username": actual_username}
            ),
            Response("getWebhookInfo", {"url": ""}),
            Response("getUpdates", packets),
            *(sent(100 + index) for index in range(1, 5)),
            Response("getUpdates", status=409),
        )
        openai = FakeOpenAI(
            analyzed(),
            generated("Очередь уже просит выходной."),
            analyzed(),
            generated("У задержки опять длинный хвост."),
            generated("Очередь растёт, потому что запросы ждут друг друга."),
            analyzed(),
            generated("Задержка требует чая."),
        )
        with (
            patch.dict(
                "os.environ",
                {
                    "TELEGRAM_BOT_TOKEN": TOKEN,
                    "BURCHOMETR_GROUPS": json.dumps(
                        {
                            GROUP: {
                                "normal_probability": 0,
                                "unhappy_probability": 0,
                            }
                        }
                    ),
                    "OPENAI_API_KEY": FAKE_KEY,
                    "BURCHOMETR_LOG_LEVEL": "DEBUG",
                },
                clear=True,
            ),
            patch("burchometr.__main__.TelegramAPI", return_value=telegram.api()),
            patch("burchometr.openai_analysis._post", openai.post),
            self.assertLogs("burchometr", "DEBUG") as logs,
        ):
            self.assertEqual(main([]), 1)
        self.assertEqual(
            [r["reply_parameters"]["message_id"] for r in telegram.sends],
            [1, 2, 3, 4],
        )
        self.assertEqual(len(openai.requests), 7)
        self.assertEqual(user_input(openai.requests[0]), "/grumble очередь")
        self.assertEqual(
            [r["text"] for r in telegram.sends],
            [
                "Очередь уже просит выходной.",
                "У задержки опять длинный хвост.",
                "Очередь растёт, потому что запросы ждут друг друга.",
                "Задержка требует чая.",
            ],
        )
        for request in (openai.requests[2], openai.requests[4], openai.requests[5]):
            self.assertIn("задержка 17 мс.", user_input(request))
            self.assertNotIn(actual_username, user_input(request).casefold())
        self.assertEqual(
            logs.output.count("DEBUG:burchometr:route_selected route=direct"), 3
        )
        self.assertEqual(
            logs.output.count("DEBUG:burchometr:route_selected route=initiative"), 8
        )

    def test_mentions_and_replies_share_deduplication_and_direct_limit(self) -> None:
        telegram = FakeTelegram(
            sent(101),
            Response("sendMessage", network_error=True),
            sent(103),
            sent(104),
            sent(105),
            sent(106),
        )
        now = 0.0
        policy = GroupPolicy(max_replies=1)
        bot = Bot(
            telegram.api(),
            {GROUP: policy, OTHER: policy},
            BOT_USERNAME,
            bot_id=BOT_ID,
            clock=lambda: now,
            draw=lambda: self.fail("Direct updates must bypass the draw"),
        )
        with self.assertLogs("burchometr", "DEBUG") as logs:
            bot.handle(update(1, "/grumble"))
            bot.handle(update(2, "/grumble"))  # Command still observes cooldown.
            bot.handle(mention_update(3))
            bot.handle(mention_update(3))
            bot.handle(mention_update(4, message_id=3))
            bot.handle(update(5, "Почему?", reply_to_message=parent(101)))
            bot.handle(mention_update(6, reply_to_message=parent(103)))
            bot.handle(mention_update(7))  # Shared budget includes the ambiguous send.
            bot.handle(mention_update(8, group=OTHER))
            now = float(DIRECT_WINDOW_SECONDS)
            bot.handle(mention_update(9, group=-1007654321098))
            bot.handle(mention_update(10, sender_bot=True))
            bot.handle(mention_update(11))
            now = float(policy.cooldown_seconds)
            bot.handle(update(12, "/grumble"))  # Still inside the initiative window.
        self.assertEqual(
            [r["reply_parameters"]["message_id"] for r in telegram.sends],
            [1, 3, 5, 6, 8, 11],
        )
        self.assertEqual(telegram.sends[2]["text"], CONTEXT_LOST_REPLY)
        for send in (telegram.sends[1], *telegram.sends[3:]):
            self.assertIn("17 мс", send["text"])
        for reason in (
            "cooldown",
            "reply_limit",
            "duplicate_update",
            "duplicate_message",
            "direct_limit",
            "group_not_allowed",
            "message_filter",
        ):
            self.assertIn(
                f"DEBUG:burchometr:update_skipped reason={reason}", logs.output
            )

    def test_runtime_logs_are_anonymous_and_debug_events_are_opt_in(self) -> None:
        private_message = "Текст с закрытым идентификатором"
        private_reply = "Ответ с закрытым идентификатором."
        private_title, private_name, private_id = (
            "Скрытый чат",
            "Скрытый автор",
            123459876,
        )
        private_url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
        raw_error = f"Ошибка со скрытыми данными {FAKE_KEY} {private_url}"
        direct = update(
            2,
            f"{private_message} @{BOT_USERNAME}",
            entities=[entity("mention", f"{private_message} ", f"@{BOT_USERNAME}")],
            chat={"id": GROUP, "type": "supergroup", "title": private_title},
        )
        direct["message"]["from"].update(id=private_id, first_name=private_name)
        for level in ("", "debug"):
            with self.subTest(level=level):
                telegram = FakeTelegram(
                    Response(
                        "getMe",
                        {"id": BOT_ID, "is_bot": True, "username": BOT_USERNAME},
                    ),
                    Response("getWebhookInfo", {"url": ""}),
                    Response(
                        "getUpdates",
                        [update(1, private_message), direct, mention_update(3)],
                    ),
                    sent(101),
                    Response(
                        "sendMessage",
                        status=403,
                        raw_body=json.dumps(
                            {
                                "ok": False,
                                "error_code": 403,
                                "description": raw_error,
                            }
                        ).encode(),
                    ),
                    Response("getUpdates", status=409),
                )
                openai = FakeOpenAI(
                    analyzed(), generated(private_reply), OSError(raw_error)
                )
                with (
                    patch.dict(
                        "os.environ",
                        {
                            "TELEGRAM_BOT_TOKEN": TOKEN,
                            "BURCHOMETR_GROUPS": json.dumps(
                                {
                                    GROUP: {
                                        "normal_probability": 0,
                                        "unhappy_probability": 0,
                                    }
                                }
                            ),
                            "OPENAI_API_KEY": FAKE_KEY,
                            **({"BURCHOMETR_LOG_LEVEL": level} if level else {}),
                        },
                        clear=True,
                    ),
                    patch(
                        "burchometr.__main__.TelegramAPI", return_value=telegram.api()
                    ),
                    patch("burchometr.openai_analysis._post", openai.post),
                    self.assertLogs("burchometr", "DEBUG") as logs,
                ):
                    self.assertEqual(main([]), 1)
                self.assertEqual(telegram.sends[0]["text"], private_reply)
                self.assertIn("17 мс", telegram.sends[1]["text"])
                self.assertIn(
                    "WARNING:burchometr:openai_failed reason=transport", logs.output
                )
                self.assertIn(
                    "WARNING:burchometr:send_failed reason=telegram_error status=403",
                    logs.output,
                )
                debug = [
                    record.getMessage()
                    for record in logs.records
                    if record.levelname == "DEBUG"
                ]
                self.assertEqual(
                    debug,
                    [
                        "text_update_received",
                        "route_selected route=initiative",
                        "update_skipped reason=probability",
                        "text_update_received",
                        "route_selected route=direct",
                        "reply_selected source=openai",
                        "send_succeeded",
                        "text_update_received",
                        "route_selected route=direct",
                        "reply_selected source=local",
                    ]
                    if level
                    else [],
                )
                for private in (
                    private_message,
                    private_reply,
                    private_title,
                    private_name,
                    str(private_id),
                    str(GROUP),
                    private_url,
                    raw_error,
                    TOKEN,
                    FAKE_KEY,
                    BOT_USERNAME,
                ):
                    self.assertNotIn(private, "\n".join(logs.output))

    def test_forwarded_mention_uses_local_reply(self) -> None:
        telegram = FakeTelegram(sent(101))
        openai = FakeOpenAI()
        with (
            asyncio.Runner() as runner,
            patch("burchometr.openai_analysis._post", openai.post),
        ):
            bot = Bot(
                telegram.api(),
                {GROUP: GroupPolicy()},
                BOT_USERNAME,
                draw=lambda: self.fail("Mention must bypass the draw"),
                openai=ResponsesAPI(FAKE_KEY, DEFAULT_OPENAI_MODEL, runner),
            )
            bot.handle(
                mention_update(
                    1,
                    forward_origin={
                        "type": "hidden_user",
                        "date": 1,
                        "sender_user_name": "Test user",
                    },
                )
            )
        self.assertIn("17 мс", telegram.sends[0]["text"])
        self.assertEqual(openai.requests, [])
