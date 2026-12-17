import logging
import re
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from random import random
from time import monotonic, sleep
from typing import Any

from .config import GroupPolicy
from .openai_analysis import (
    MAX_FOLLOW_UP_CHARS,
    MAX_INPUT_CHARS,
    MAX_QUESTION_CHARS,
    MAX_TOPIC_CHARS,
    ResponsesAPI,
    bounded_text,
)
from .replies import UNHAPPY, clean_text, grumble
from .telegram import TelegramAPI, TelegramError

LOGGER = logging.getLogger("burchometr")
COMMAND = re.compile(r"/grumble(?:@(?P<target>[a-zA-Z0-9_]+))?", re.IGNORECASE)
ADDRESSED_COMMAND = re.compile(r"(?<!\S)/[a-zA-Z0-9_]+@([a-zA-Z0-9_]+)\b")
SENSITIVE_ENTITIES = ("url", "text_link", "phone_number", "email", "mention")
OPENAI_EXCLUDED_ENTITIES = ("text_mention", "blockquote", "expandable_blockquote")
FOLLOW_UP_WINDOW_SECONDS = 60
MAX_FOLLOW_UPS = 3
CONTEXT_TTL_SECONDS = 20 * 60
MAX_CONTEXTS_PER_CHAT = 32
CONTEXT_LOST_REPLY = "Потерял нить. Напомни тему через /grumble."
FOLLOW_UP_FALLBACK = "Сейчас не получается развернуть мысль. Попробуй ещё раз."


def topic_id(message: dict[str, Any]) -> int | None:
    thread = message.get("message_thread_id")
    if message.get("is_topic_message") is True and type(thread) is int:
        return thread
    return None


@dataclass(frozen=True)
class Message:
    chat_id: int
    message_id: int
    thread_id: int | None
    text: str
    sensitive_ranges: list[tuple[int, int]]
    openai_excluded_ranges: list[tuple[int, int]]
    exclude_from_openai: bool

    @classmethod
    def from_update(cls, update: dict[str, Any]) -> "Message | None":
        message = update.get("message")
        if not isinstance(message, dict):
            return None
        chat = message.get("chat")
        sender = message.get("from")
        if (
            not isinstance(chat, dict)
            or chat.get("type") not in ("group", "supergroup")
            or not isinstance(sender, dict)
            or sender.get("is_bot") is not False
            or "sender_chat" in message
        ):
            return None
        chat_id, message_id = chat.get("id"), message.get("message_id")
        if type(chat_id) is not int or chat_id >= 0:
            return None
        if type(message_id) is not int or message_id <= 0:
            return None
        text = message.get("text")
        entities = message.get("entities")
        if not isinstance(text, str):
            text = message.get("caption")
            entities = message.get("caption_entities")
        if not isinstance(text, str) or not text.strip():
            return None
        ranges = []
        excluded_ranges = []
        exclude_from_openai = (
            "forward_origin" in message
            or "forward_date" in message
            or message.get("is_automatic_forward") is True
        )
        if isinstance(entities, list):
            text_units = len(text.encode("utf-16-le", errors="surrogatepass")) // 2
            for entity in entities:
                if not isinstance(entity, dict):
                    continue
                entity_type = entity.get("type")
                if entity_type not in SENSITIVE_ENTITIES + OPENAI_EXCLUDED_ENTITIES:
                    continue
                offset, length = entity.get("offset"), entity.get("length")
                if (
                    type(offset) is not int
                    or type(length) is not int
                    or not 0 <= offset < offset + length <= text_units
                ):
                    exclude_from_openai = True
                    continue
                if entity_type in SENSITIVE_ENTITIES:
                    ranges.append((offset, length))
                else:
                    excluded_ranges.append((offset, length))
        return cls(
            chat_id,
            message_id,
            topic_id(message),
            text,
            ranges,
            excluded_ranges,
            exclude_from_openai,
        )

    def openai_source(
        self, *, command: bool = False, limit: int = MAX_INPUT_CHARS
    ) -> str:
        if self.exclude_from_openai:
            return ""
        ranges = self.sensitive_ranges + self.openai_excluded_ranges
        if command:
            # Keep the arguments while stripping the original command and username.
            stripped = self.text.lstrip()
            prefix_end = (
                len(self.text) - len(stripped) + len(stripped.split(maxsplit=1)[0])
            )
            ranges.append((0, prefix_end))
        source = clean_text(self.text, ranges).strip()
        return bounded_text(f"/grumble {source}" if command else source, limit)


@dataclass(frozen=True)
class Conversation:
    topic: str
    previous_reply: str
    expires_at: float


@dataclass
class GroupState:
    seen_messages: set[int] = field(default_factory=set)
    last_reply: float | None = None
    replies: deque[float] = field(default_factory=deque)
    follow_ups: deque[float] = field(default_factory=deque)
    conversations: OrderedDict[int, Conversation] = field(default_factory=OrderedDict)

    def can_reply(self, now: float, policy: GroupPolicy) -> bool:
        while self.replies and now - self.replies[0] >= policy.window_seconds:
            self.replies.popleft()
        if (
            self.last_reply is not None
            and now - self.last_reply < policy.cooldown_seconds
        ):
            return False
        return len(self.replies) < policy.max_replies

    def record_send(self, now: float) -> None:
        self.last_reply = now
        self.replies.append(now)

    def can_follow_up(self, now: float) -> bool:
        while self.follow_ups and now - self.follow_ups[0] >= FOLLOW_UP_WINDOW_SECONDS:
            self.follow_ups.popleft()
        return len(self.follow_ups) < MAX_FOLLOW_UPS

    def expire_contexts(self, now: float) -> None:
        for message_id, context in list(self.conversations.items()):
            if context.expires_at <= now:
                del self.conversations[message_id]

    def remember(self, message_id: int, context: Conversation, now: float) -> None:
        self.expire_contexts(now)
        if context.expires_at <= now:
            return
        self.conversations[message_id] = context
        self.conversations.move_to_end(message_id)
        if len(self.conversations) > MAX_CONTEXTS_PER_CHAT:
            self.conversations.popitem(last=False)


def retry_read[T](operation: Callable[[], T], wait: Callable[[float], None]) -> T:
    delay = 1
    while True:
        try:
            return operation()
        except TelegramError as error:
            if not error.retryable:
                raise
            pause = max(delay, error.retry_after or 0)
            LOGGER.warning("%s. Повтор через %d с.", error, pause)
            wait(pause)
            delay = min(delay * 2, 30)


def poll_updates(
    api: TelegramAPI,
    wait: Callable[[float], None],
    *,
    on_poll: Callable[[], None] | None = None,
) -> Iterator[dict[str, Any]]:
    offset: int | None = None
    while True:
        updates = retry_read(partial(api.get_updates, offset), wait)
        if on_poll is not None:
            on_poll()
        yield from updates
        # A successful empty poll has acknowledged the previous batch. Omit its
        # offset thereafter so a new ID chosen after a week of quiet can be read.
        offset = 1 + max(update["update_id"] for update in updates) if updates else None


class Bot:
    def __init__(
        self,
        api: TelegramAPI,
        groups: dict[int, GroupPolicy],
        username: str,
        *,
        bot_id: int | None = None,
        clock: Callable[[], float] = monotonic,
        draw: Callable[[], float] = random,
        wait: Callable[[float], None] = sleep,
        openai: ResponsesAPI | None = None,
    ) -> None:
        self.api = api
        self.groups = groups
        self.username = username.casefold()
        self.bot_id = bot_id
        self.clock = clock
        self.draw = draw
        self.wait = wait
        self.openai = openai
        self.state = {chat_id: GroupState() for chat_id in groups}
        self.seen_updates: set[int] = set()

    def run(self) -> None:
        for update in poll_updates(self.api, self.wait, on_poll=self._expire_contexts):
            self.handle(update)

    def _expire_contexts(self) -> None:
        now = self.clock()
        for state in self.state.values():
            state.expire_contexts(now)

    def handle(self, update: dict[str, Any]) -> None:
        message = Message.from_update(update)
        if message is None or message.chat_id not in self.groups:
            return
        update_id = update["update_id"]
        if update_id in self.seen_updates:
            return
        self.seen_updates.add(update_id)
        state = self.state[message.chat_id]
        if message.message_id in state.seen_messages:
            return
        state.seen_messages.add(message.message_id)

        text = message.text.strip()
        first_word = text.split(maxsplit=1)[0]
        command = COMMAND.fullmatch(first_word)
        if command:
            target = command["target"]
            if target and target.casefold() != self.username:
                return
        elif first_word.startswith("/") or any(
            target.casefold() != self.username
            for target in ADDRESSED_COMMAND.findall(text)
        ):
            return

        if not command:
            previous_id = self._reply_to_bot(update["message"], message)
            if previous_id is not None:
                self._continue(message, state, previous_id)
                return

        policy = self.groups[message.chat_id]
        if not state.can_reply(self.clock(), policy):
            return
        draw = None if command else self.draw()
        if draw is not None and draw >= policy.unhappy_probability:
            return

        source = ""
        analysis = None
        if self.openai is not None:
            source = message.openai_source(command=bool(command))
            analysis = self.openai.analyze(source)

        if draw is not None:
            unhappy = (
                analysis.unhappy if analysis is not None else bool(UNHAPPY.search(text))
            )
            probability = (
                policy.unhappy_probability if unhappy else policy.normal_probability
            )
            if draw >= probability:
                return
        reply = None
        if analysis is not None and self.openai is not None:
            reply = self.openai.generate(source, analysis)
        if reply is None:
            reply = grumble(message.text, message.sensitive_ranges)
        try:
            self._send_with_context(
                message, state, reply, bounded_text(source, MAX_TOPIC_CHARS)
            )
        finally:
            # A timeout can hide a successful send. Budget it conservatively.
            state.record_send(self.clock())

    def _reply_to_bot(self, packet: dict[str, Any], message: Message) -> int | None:
        if self.bot_id is None or "external_reply" in packet:
            return None
        previous = packet.get("reply_to_message")
        if not isinstance(previous, dict) or "sender_chat" in previous:
            return None
        sender, chat = previous.get("from"), previous.get("chat")
        if (
            not isinstance(sender, dict)
            or sender.get("is_bot") is not True
            or type(sender.get("id")) is not int
            or sender["id"] != self.bot_id
            or not isinstance(chat, dict)
            or type(chat.get("id")) is not int
            or chat["id"] != message.chat_id
            or topic_id(previous) != message.thread_id
        ):
            return None
        previous_id = previous.get("message_id")
        return previous_id if type(previous_id) is int and previous_id > 0 else None

    def _continue(self, message: Message, state: GroupState, previous_id: int) -> None:
        now = self.clock()
        if not state.can_follow_up(now):
            return
        state.expire_contexts(now)
        context = state.conversations.get(previous_id)
        reply = CONTEXT_LOST_REPLY
        if context is not None:
            reply = FOLLOW_UP_FALLBACK
            question = message.openai_source(limit=MAX_QUESTION_CHARS)
            if self.openai is not None and question:
                answer = self.openai.follow_up(
                    question, context.topic, context.previous_reply
                )
                if answer is not None:
                    reply = answer
        try:
            if context is None:
                self._send(message, reply)
            else:
                self._send_with_context(
                    message, state, reply, context.topic, expires_at=context.expires_at
                )
        finally:
            # Continuations have a separate budget, including ambiguous sends.
            state.follow_ups.append(self.clock())

    def _send_with_context(
        self,
        message: Message,
        state: GroupState,
        reply: str,
        topic: str,
        *,
        expires_at: float | None = None,
    ) -> None:
        sent_id = self._send(message, reply)
        if sent_id is not None and self.bot_id is not None and topic:
            now = self.clock()
            previous_reply = bounded_text(clean_text(reply, []), MAX_FOLLOW_UP_CHARS)
            deadline = now + CONTEXT_TTL_SECONDS if expires_at is None else expires_at
            state.remember(sent_id, Conversation(topic, previous_reply, deadline), now)

    def _send(self, message: Message, text: str) -> int | None:
        for attempt in range(2):
            try:
                return self.api.send_reply(
                    message.chat_id, message.message_id, text, message.thread_id
                )
            except TelegramError as error:
                if error.code == 401:
                    raise
                if error.code != 429:
                    LOGGER.warning("%s. Отправка без повтора.", error)
                    return None
                pause = error.retry_after or 2
                LOGGER.warning("%s. Пауза %d с.", error, pause)
                self.wait(pause)
                if attempt == 1:
                    LOGGER.warning(
                        "sendMessage: повторная отправка отклонена лимитом Telegram."
                    )
        return None
