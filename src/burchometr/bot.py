import logging
import re
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from random import random
from time import monotonic, sleep
from typing import Any

from .config import GroupPolicy
from .openai_analysis import ResponsesAPI, bounded_text
from .replies import UNHAPPY, clean_text, grumble
from .telegram import TelegramAPI, TelegramError

LOGGER = logging.getLogger("burchometr")
COMMAND = re.compile(r"/grumble(?:@(?P<target>[a-zA-Z0-9_]+))?", re.IGNORECASE)
ADDRESSED_COMMAND = re.compile(r"(?<!\S)/[a-zA-Z0-9_]+@([a-zA-Z0-9_]+)\b")
SENSITIVE_ENTITIES = ("url", "text_link", "phone_number", "email", "mention")
OPENAI_EXCLUDED_ENTITIES = ("text_mention", "blockquote", "expandable_blockquote")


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
        thread = message.get("message_thread_id")
        if message.get("is_topic_message") is not True or type(thread) is not int:
            thread = None
        return cls(
            chat_id,
            message_id,
            thread,
            text,
            ranges,
            excluded_ranges,
            exclude_from_openai,
        )


@dataclass
class GroupState:
    seen_messages: set[int] = field(default_factory=set)
    last_reply: float | None = None
    replies: deque[float] = field(default_factory=deque)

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
    api: TelegramAPI, wait: Callable[[float], None]
) -> Iterator[dict[str, Any]]:
    offset: int | None = None
    while True:
        updates = retry_read(partial(api.get_updates, offset), wait)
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
        clock: Callable[[], float] = monotonic,
        draw: Callable[[], float] = random,
        wait: Callable[[float], None] = sleep,
        openai: ResponsesAPI | None = None,
    ) -> None:
        self.api = api
        self.groups = groups
        self.username = username.casefold()
        self.clock = clock
        self.draw = draw
        self.wait = wait
        self.openai = openai
        self.state = {chat_id: GroupState() for chat_id in groups}
        self.seen_updates: set[int] = set()

    def run(self) -> None:
        for update in poll_updates(self.api, self.wait):
            self.handle(update)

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

        policy = self.groups[message.chat_id]
        if not state.can_reply(self.clock(), policy):
            return
        draw = None if command else self.draw()
        if draw is not None and draw >= policy.unhappy_probability:
            return

        source = ""
        analysis = None
        if self.openai is not None and not message.exclude_from_openai:
            ranges = message.sensitive_ranges + message.openai_excluded_ranges
            if command:
                # Mask the original command before scrubbing its arguments and
                # give the model the canonical command without the bot username.
                prefix_end = (
                    len(message.text) - len(message.text.lstrip()) + len(first_word)
                )
                ranges.append((0, prefix_end))
            source = clean_text(message.text, ranges).strip()
            if command:
                source = f"/grumble {source}"
            source = bounded_text(source)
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
            self._send(message, reply)
        finally:
            # A timeout can hide a successful send. Budget it conservatively.
            state.record_send(self.clock())

    def _send(self, message: Message, text: str) -> None:
        for attempt in range(2):
            try:
                self.api.send_reply(
                    message.chat_id, message.message_id, text, message.thread_id
                )
                return
            except TelegramError as error:
                if error.code == 401:
                    raise
                if error.code != 429:
                    LOGGER.warning("%s. Отправка без повтора.", error)
                    return
                pause = error.retry_after or 2
                LOGGER.warning("%s. Пауза %d с.", error, pause)
                self.wait(pause)
                if attempt == 1:
                    LOGGER.warning(
                        "sendMessage: повторная отправка отклонена лимитом Telegram."
                    )
