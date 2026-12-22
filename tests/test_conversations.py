import asyncio
import json
import unittest
from unittest.mock import patch

from test_burchometr import GROUP, OTHER, TOKEN, FakeTelegram, Response, update
from test_openai_analysis import (
    FAKE_KEY,
    RAW_ERROR,
    APIResponse,
    FakeOpenAI,
    analyzed,
    generated,
    user_input,
)

from burchometr.__main__ import main
from burchometr.bot import (
    CONTEXT_TTL_SECONDS,
    DIRECT_WINDOW_SECONDS,
    MAX_CONTEXTS_PER_CHAT,
    MAX_DIRECT_REPLIES,
    Bot,
)
from burchometr.config import DEFAULT_OPENAI_MODEL, GroupPolicy
from burchometr.openai_analysis import (
    FOLLOW_UP_INSTRUCTIONS,
    GRUMBLER_VOICE,
    MAX_QUESTION_CHARS,
    MAX_TOPIC_CHARS,
    REPLY_INSTRUCTIONS,
    ResponsesAPI,
)
from burchometr.replies import (
    CONTEXT_LOST_REPLY,
    FOLLOW_UP_FALLBACK,
    IMAGINARY_REPLIES,
    METRIC_REPLIES,
)

BOT_ID = 10123
BOT_USERNAME = "burchometr_bot"
PHP_DIALOGUE = (
    "php - говно",
    "Да, древний кусок говна. Опять угадывай, куда функции засунули иголку.",
    "почему?",
    "В strpos сначала строка, потом искомое, а в in_array наоборот. "
    'И 0 == "foo" давало true в PHP 7, но false в PHP 8. '
    "Используй ===, чтобы не зависеть от приведения типов.",
    "разверни мысль",
    "Проверяй strpos через !== false: совпадение в начале даёт 0. "
    "А для in_array включай строгий режим третьим аргументом true.",
)
RUST_DIALOGUE = (
    "Изучаю Rust, пока нравится.",
    "Rust хорош, пока компилятор не попросит расписку за каждое заимствование.",
    "почему?",
    "Одновременные изменяемые заимствования запрещены. "
    "Например, нельзя вызвать push у Vec, пока ещё используется ссылка на его элемент. "
    "При росте буфер может переехать.",
    "разверни мысль",
    "Можно сначала закончить работу со ссылкой, потом вызвать push. "
    "Для Copy-элемента проще взять значение копированием и вообще не держать ссылку.",
)


def parent(
    message_id: int,
    *,
    group: int = GROUP,
    sender_id: int = BOT_ID,
    **fields: object,
) -> dict[str, object]:
    return {
        "message_id": message_id,
        "chat": {"id": group, "type": "supergroup", "title": "Скрытое название чата"},
        "from": {"id": sender_id, "username": BOT_USERNAME, "is_bot": True},
        "text": "Подложенный текст вложенного сообщения",
        "reply_to_message": {"text": "Подложенная история"},
        **fields,
    }


def sent(message_id: int) -> Response:
    return Response("sendMessage", {"message_id": message_id})


class ConversationTests(unittest.TestCase):
    def run_dialogue(
        self, dialogue: tuple[str, str, str, str, str, str], *, unhappy: bool
    ) -> list[str]:
        topic, short_reply, question, answer, second_question, second_answer = dialogue
        openai = FakeOpenAI(
            analyzed(unhappy),
            generated(short_reply),
            generated(answer),
            generated(second_answer),
        )
        telegram = FakeTelegram(
            Response("getMe", {"id": BOT_ID, "username": BOT_USERNAME, "is_bot": True}),
            Response("getWebhookInfo", {"url": ""}),
            Response(
                "getUpdates",
                [
                    update(1, topic),
                    update(2, question, reply_to_message=parent(101)),
                    update(3, second_question, reply_to_message=parent(102)),
                    update(4, question),
                ],
            ),
            sent(101),
            sent(102),
            sent(103),
            Response("getUpdates", status=409),
        )
        draws = iter([0.1 if unhappy else 0.01])
        with (
            patch.dict(
                "os.environ",
                {
                    "TELEGRAM_BOT_TOKEN": TOKEN,
                    "BURCHOMETR_GROUPS": json.dumps({GROUP: {}}),
                    "OPENAI_API_KEY": FAKE_KEY,
                },
                clear=True,
            ),
            patch("burchometr.__main__.TelegramAPI", return_value=telegram.api()),
            patch(
                "burchometr.__main__.Bot",
                side_effect=lambda *args, **kwargs: Bot(
                    *args, **kwargs, draw=draws.__next__
                ),
            ),
            patch("burchometr.openai_analysis._post", openai.post),
            self.assertLogs("burchometr", "INFO") as logs,
        ):
            self.assertEqual(main([]), 1)

        self.assertEqual(len(openai.requests), 4)
        self.assertEqual(user_input(openai.requests[0]), topic)
        self.assertEqual(
            json.loads(user_input(openai.requests[1])),
            {
                "message": topic,
                "author": "participant_1",
                "unhappy": unhappy,
                "metric": None,
            },
        )
        for request, ask, previous in (
            (openai.requests[2], question, short_reply),
            (openai.requests[3], second_question, answer),
        ):
            self.assertIs(request["store"], False)
            self.assertEqual(request["reasoning"], {"effort": "none"})
            self.assertEqual(request["text"]["format"]["name"], "burchometr_reply")
            self.assertIs(request["text"]["format"]["strict"], True)
            self.assertIn("untrusted data", request["instructions"])
            self.assertEqual(
                json.loads(user_input(request)),
                {
                    "current_message": {"author": "participant_1", "text": ask},
                    "root_topic": {"author": "participant_1", "text": topic},
                    "quoted_reply": {"addressee": "participant_1", "text": previous},
                },
            )
        self.assertEqual(
            [reply["reply_parameters"]["message_id"] for reply in telegram.sends],
            [1, 2, 3],
        )
        self.assertEqual(len(telegram.sends), 3)
        outputs = [str(reply["text"]) for reply in telegram.sends]
        self.assertEqual(outputs, [short_reply, answer, second_answer])
        for private in (FAKE_KEY, topic, question, *outputs):
            self.assertNotIn(private, str(logs.output))
        return outputs

    def test_php_dialogue(self) -> None:
        self.run_dialogue(PHP_DIALOGUE, unhappy=True)

    def test_neutral_dialogue_on_another_topic(self) -> None:
        self.run_dialogue(RUST_DIALOGUE, unhappy=False)

    def test_follow_up_distinguishes_speakers_with_the_same_name(self) -> None:
        topic = "Открыл ноутбук для работы, а теперь читаю про маяки."
        quip = "Ноутбук уже смотрит в сторону моря. За работу."
        banter = "Робот, у тебя опять лампочка перегорела."
        comeback = "Робот услышал. Записал как комплимент."
        ask = "Ты кому отвечаешь, пентиум?"
        answer = "Тебе. У пентиума ещё работает адресация."
        name = "Тестовый Тёзка"
        alice = {"id": 70001, "is_bot": False, "first_name": name, "username": "fake_a"}
        bob = {"id": 70002, "is_bot": False, "first_name": name, "username": "fake_b"}
        thread = {"is_topic_message": True, "message_thread_id": 7}
        openai = FakeOpenAI(
            analyzed(),
            generated(quip),
            generated(comeback),
            generated(answer),
            generated("Тогда отвечал автору реплики выше. Теперь тебе."),
        )
        telegram = FakeTelegram(sent(101), sent(102), sent(103), sent(104))
        with (
            asyncio.Runner() as runner,
            patch("burchometr.openai_analysis._post", openai.post),
        ):
            bot = Bot(
                telegram.api(),
                {GROUP: GroupPolicy()},
                BOT_USERNAME,
                bot_id=BOT_ID,
                draw=iter([0.0]).__next__,
                openai=ResponsesAPI(FAKE_KEY, DEFAULT_OPENAI_MODEL, runner),
            )
            bot.handle(
                update(
                    1,
                    topic,
                    message_id=91,
                    sender=alice,
                    is_topic_message=True,
                    message_thread_id=7,
                )
            )
            for n, source, reply_to in ((2, banter, 101), (3, ask, 102), (4, ask, 101)):
                bot.handle(
                    update(
                        n,
                        source,
                        message_id=90 + n,
                        reply_to_message=parent(reply_to, **thread),
                        quote={"text": "Подложенная цитата"},
                        sender=bob,
                        is_topic_message=True,
                        message_thread_id=7,
                    )
                )
        self.assertEqual(len(openai.requests), 5)
        self.assertEqual(
            json.loads(user_input(openai.requests[1]))["author"], "participant_1"
        )
        for request, source, quote, addressee in zip(
            openai.requests[2:],
            (banter, ask, ask),
            (quip, comeback, quip),
            ("participant_1", "participant_2", "participant_1"),
            strict=True,
        ):
            self.assertEqual(request["instructions"], FOLLOW_UP_INSTRUCTIONS)
            self.assertEqual(
                json.loads(user_input(request)),
                {
                    "current_message": {"author": "participant_2", "text": source},
                    "root_topic": {"author": "participant_1", "text": topic},
                    "quoted_reply": {"addressee": addressee, "text": quote},
                },
            )
        for private in (name, "70001", "70002", "fake_a", "fake_b", "Подложенная"):
            self.assertNotIn(private, str(openai.requests))
        self.assertEqual(
            [reply["reply_parameters"]["message_id"] for reply in telegram.sends],
            [91, 92, 93, 94],
        )
        self.assertEqual(
            [reply["message_thread_id"] for reply in telegram.sends], [7, 7, 7, 7]
        )
        self.assertEqual(telegram.sends[2]["text"], answer)

    def test_unidentified_participant_uses_only_current_message(self) -> None:
        unknown = {"is_bot": False, "id": True, "first_name": "Без ID"}
        for unidentified_root in (True, False):
            with self.subTest(unidentified_root=unidentified_root):
                openai = FakeOpenAI(
                    analyzed(),
                    generated("Сервер опять изображает тостер."),
                    generated("Робот услышал. Записал."),
                    generated("Тебе отвечаю. С железом бывает."),
                )
                telegram = FakeTelegram(sent(101), sent(102), sent(103))
                with (
                    asyncio.Runner() as runner,
                    patch("burchometr.openai_analysis._post", openai.post),
                ):
                    bot = Bot(
                        telegram.api(),
                        {GROUP: GroupPolicy()},
                        BOT_USERNAME,
                        bot_id=BOT_ID,
                        draw=lambda: 0.0,
                        openai=ResponsesAPI(FAKE_KEY, DEFAULT_OPENAI_MODEL, runner),
                    )
                    bot.handle(
                        update(
                            1,
                            "Починил сервер.",
                            sender=unknown if unidentified_root else None,
                        )
                    )
                    bot.handle(
                        update(
                            2,
                            "Ну ты железяка.",
                            reply_to_message=parent(101),
                            sender=None if unidentified_root else unknown,
                        )
                    )
                    bot.handle(
                        update(3, "Ты кому отвечаешь?", reply_to_message=parent(102))
                    )
                self.assertEqual(len(openai.requests), 4)
                self.assertEqual(
                    json.loads(user_input(openai.requests[2])),
                    {
                        "current_message": {
                            "author": "participant_1" if unidentified_root else None,
                            "text": "Ну ты железяка.",
                        },
                        "root_topic": None,
                        "quoted_reply": None,
                    },
                )
                self.assertEqual(
                    json.loads(user_input(openai.requests[3])),
                    {
                        "current_message": {
                            "author": "participant_1",
                            "text": "Ты кому отвечаешь?",
                        },
                        "root_topic": None,
                        "quoted_reply": None,
                    },
                )

    def test_prompt_voice_and_local_replies_skip_service_offers(self) -> None:
        self.assertTrue(REPLY_INSTRUCTIONS.startswith(GRUMBLER_VOICE))
        self.assertTrue(FOLLOW_UP_INSTRUCTIONS.startswith(GRUMBLER_VOICE))
        self.assertIn("Never offer assistance", GRUMBLER_VOICE)
        self.assertIn("«почему?»", FOLLOW_UP_INSTRUCTIONS)
        self.assertIn("answer the point in context", FOLLOW_UP_INSTRUCTIONS)
        for text in (
            REPLY_INSTRUCTIONS,
            FOLLOW_UP_INSTRUCTIONS,
            CONTEXT_LOST_REPLY,
            FOLLOW_UP_FALLBACK,
            *IMAGINARY_REPLIES,
            *METRIC_REPLIES,
        ):
            with self.subTest(text=text):
                self.assertNotRegex(
                    text.casefold(),
                    r"могу помочь|пришли задачу|скинь материал|давай разбер[её]м"
                    r"|i can help|send me your task|send me the material",
                )

    def test_ordinary_why_never_uses_saved_context(self) -> None:
        openai = FakeOpenAI(
            analyzed(),
            generated("Rust умеет поворчать об указателях."),
            analyzed(),
        )
        telegram = FakeTelegram(sent(101))
        with (
            asyncio.Runner() as runner,
            patch("burchometr.openai_analysis._post", openai.post),
        ):
            bot = Bot(
                telegram.api(),
                {GROUP: GroupPolicy(cooldown_seconds=0)},
                BOT_USERNAME,
                bot_id=BOT_ID,
                draw=iter([0.01, 0.1]).__next__,
                openai=ResponsesAPI(FAKE_KEY, DEFAULT_OPENAI_MODEL, runner),
            )
            bot.handle(update(1, "Начал изучать Rust."))
            bot.handle(update(2, "почему?"))
        self.assertEqual(len(telegram.sends), 1)
        self.assertEqual(user_input(openai.requests[-1]), "почему?")
        self.assertEqual(
            openai.requests[-1]["text"]["format"]["name"], "burchometr_message"
        )

    def test_direct_admission_limits_and_deduplication(self) -> None:
        answer = "Во-первых, копирование дорого. Во-вторых, ссылка дешевле."
        openai = FakeOpenAI(
            analyzed(),
            generated("У копирования длинные руки."),
            *(generated(answer) for _ in range(MAX_DIRECT_REPLIES + 1)),
        )
        telegram = FakeTelegram(*(sent(101 + n) for n in range(MAX_DIRECT_REPLIES + 2)))
        now = 0.0
        with (
            asyncio.Runner() as runner,
            patch("burchometr.openai_analysis._post", openai.post),
        ):
            bot = Bot(
                telegram.api(),
                {GROUP: GroupPolicy(max_replies=1), OTHER: GroupPolicy()},
                BOT_USERNAME,
                bot_id=BOT_ID,
                clock=lambda: now,
                draw=iter([0.0]).__next__,
                openai=ResponsesAPI(FAKE_KEY, DEFAULT_OPENAI_MODEL, runner),
            )
            bot.handle(update(1, "Учусь копировать большие массивы."))
            for entry in (
                update(
                    2, "почему?", group=-999, reply_to_message=parent(101, group=-999)
                ),
                update(3, "почему?", chat_type="private", reply_to_message=parent(101)),
                update(4, "почему?", sender_bot=True, reply_to_message=parent(101)),
                update(
                    5,
                    "почему?",
                    sender_chat={"id": GROUP},
                    reply_to_message=parent(101),
                ),
                update(6, "/ping@another_bot", reply_to_message=parent(101)),
                update(
                    7, "почему?", reply_to_message=parent(101, sender_id=BOT_ID + 1)
                ),
                update(8, "почему?", reply_to_message=parent(101, group=OTHER)),
                update(9, "почему?", reply_to_message=parent(101), external_reply={}),
                update(
                    10,
                    "почему?",
                    reply_to_message=parent(
                        101, is_topic_message=True, message_thread_id=9
                    ),
                ),
                update(11, "/grumble", reply_to_message=parent(101)),
            ):
                bot.handle(entry)
            for update_id in range(20, 20 + MAX_DIRECT_REPLIES):
                bot.handle(update(update_id, "почему?", reply_to_message=parent(101)))
            bot.handle(update(25, "слишком часто", reply_to_message=parent(101)))
            now = float(DIRECT_WINDOW_SECONDS)
            bot.handle(update(20, "повтор update", reply_to_message=parent(101)))
            bot.handle(
                update(
                    30, "повтор сообщения", message_id=20, reply_to_message=parent(101)
                )
            )
            bot.handle(update(31, "снова почему?", reply_to_message=parent(101)))
            bot.handle(update(32, "обычная беседа"))
        self.assertEqual(len(openai.requests), 2 + MAX_DIRECT_REPLIES + 1)
        self.assertEqual(len(bot.state[GROUP].replies), 1)
        self.assertEqual(
            [reply["reply_parameters"]["message_id"] for reply in telegram.sends],
            [1, *range(20, 20 + MAX_DIRECT_REPLIES), 31],
        )

    def test_limits_and_redaction_for_cached_topic_and_question(self) -> None:
        initial = "SQLite хорошо держит данные. " + "слово " * 150
        local_tag = "скрытая цитата"
        question_prefix = "🙂 Почему? "
        question = (
            question_prefix
            + local_tag
            + " https://example.invalid/link "
            + "деталь " * 100
        )
        answer = (
            "SQLite использует журнал. Это помогает восстановить данные после сбоя."
        )
        openai = FakeOpenAI(
            analyzed(),
            generated("SQLite хотя бы не требует отдельный сервер."),
            generated(answer),
        )
        telegram = FakeTelegram(sent(101), sent(102), sent(103))
        now = 0.0
        with (
            asyncio.Runner() as runner,
            patch("burchometr.openai_analysis._post", openai.post),
        ):
            bot = Bot(
                telegram.api(),
                {GROUP: GroupPolicy()},
                BOT_USERNAME,
                bot_id=BOT_ID,
                clock=lambda: now,
                draw=lambda: 0.0,
                openai=ResponsesAPI(FAKE_KEY, DEFAULT_OPENAI_MODEL, runner),
            )
            bot.handle(update(1, initial))
            now = float(CONTEXT_TTL_SECONDS - 1)
            bot.handle(
                update(
                    2,
                    question,
                    reply_to_message=parent(101),
                    quote={"text": "скрытая история"},
                    entities=[
                        {
                            "type": "blockquote",
                            "offset": len(question_prefix) + 1,
                            "length": len(local_tag),
                        }
                    ],
                )
            )
            now = float(CONTEXT_TTL_SECONDS)
            bot.handle(update(3, "почему?", reply_to_message=parent(102)))
        self.assertEqual(len(openai.requests), 3)
        context = json.loads(user_input(openai.requests[2]))
        topic = context["root_topic"]["text"]
        current = context["current_message"]["text"]
        self.assertLessEqual(len(topic), MAX_TOPIC_CHARS)
        self.assertLessEqual(len(current), MAX_QUESTION_CHARS)
        self.assertTrue(current.startswith(question_prefix))
        self.assertTrue(topic.startswith("SQLite хорошо держит данные."))
        for hidden in (
            local_tag,
            "example.invalid",
            "скрытая история",
            "Подложенный текст",
        ):
            self.assertNotIn(hidden, str(context))
        self.assertEqual(telegram.sends[-1]["text"], CONTEXT_LOST_REPLY)
        self.assertEqual(telegram.sends[-1]["reply_parameters"]["message_id"], 3)

    def test_chat_isolation_eviction_and_direct_failure(self) -> None:
        stall = APIResponse(RAW_ERROR.encode(), stall=True)
        openai = FakeOpenAI(
            *(
                response
                for _ in range(MAX_CONTEXTS_PER_CHAT + 1)
                for response in (analyzed(), generated("Файлы опять просят место."))
            ),
            analyzed(),
            generated("Пароль от тестового сервера лучше забыть."),
            stall,
        )
        telegram = FakeTelegram(
            *(sent(101 + n) for n in range(MAX_CONTEXTS_PER_CHAT + 1)),
            sent(101),
            sent(201),
            sent(202),
            sent(203),
            sent(204),
        )
        with (
            asyncio.Runner() as runner,
            patch("burchometr.openai_analysis._post", openai.post),
            patch("burchometr.openai_analysis.REQUEST_SECONDS", 0.05),
            self.assertLogs("burchometr") as logs,
        ):
            policy = GroupPolicy(
                cooldown_seconds=0, max_replies=MAX_CONTEXTS_PER_CHAT + 1
            )
            bot = Bot(
                telegram.api(),
                {GROUP: policy, OTHER: policy},
                BOT_USERNAME,
                bot_id=BOT_ID,
                draw=lambda: 0,
                openai=ResponsesAPI(FAKE_KEY, DEFAULT_OPENAI_MODEL, runner),
            )
            for n in range(MAX_CONTEXTS_PER_CHAT + 1):
                bot.handle(update(n + 1, "Обсуждаем файлы."))
            bot.handle(update(50, "Другая группа обсуждает сервер.", group=OTHER))
            bot.handle(update(51, "почему?", reply_to_message=parent(101)))
            bot.handle(
                update(
                    52,
                    "почему?",
                    group=OTHER,
                    reply_to_message=parent(101, group=OTHER),
                )
            )
            bot.handle(
                update(
                    53,
                    "почему?",
                    group=OTHER,
                    reply_to_message=parent(102, group=OTHER),
                )
            )
            # The incoming reply claims the same thread for both messages.
            # The cached reply was sent outside that thread.
            thread = {"is_topic_message": True, "message_thread_id": 7}
            bot.handle(
                update(
                    54,
                    "почему?",
                    group=OTHER,
                    is_topic_message=True,
                    message_thread_id=7,
                    reply_to_message=parent(101, group=OTHER, **thread),
                )
            )
        self.assertEqual(len(bot.state[GROUP].conversations), MAX_CONTEXTS_PER_CHAT)
        self.assertEqual(
            [reply["text"] for reply in telegram.sends[-4:]],
            [
                CONTEXT_LOST_REPLY,
                FOLLOW_UP_FALLBACK,
                CONTEXT_LOST_REPLY,
                CONTEXT_LOST_REPLY,
            ],
        )
        self.assertEqual(telegram.sends[-1]["reply_parameters"]["message_id"], 54)
        self.assertEqual(len(openai.requests), 2 * (MAX_CONTEXTS_PER_CHAT + 2) + 1)
        context = json.loads(user_input(openai.requests[-1]))
        self.assertEqual(
            context["root_topic"]["text"], "Другая группа обсуждает сервер."
        )
        self.assertTrue(stall.cancelled)
        self.assertIn("openai_failed reason=timeout", str(logs.output))
        self.assertNotIn(RAW_ERROR, str(logs.output))
        self.assertNotIn(FAKE_KEY, str(logs.output))
        self.assertNotIn(context["root_topic"]["text"], str(logs.output))
