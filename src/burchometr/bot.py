import logging
import re
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from random import random
from time import monotonic, sleep
from typing import Any, Literal

from .config import GroupPolicy
from .openai_analysis import (
    MAX_FOLLOW_UP_CHARS,
    MAX_INPUT_CHARS,
    MAX_QUESTION_CHARS,
    MAX_TOPIC_CHARS,
    Analysis,
    ResponsesAPI,
    Utterance,
    bounded_text,
)
from .replies import (
    CONTEXT_LOST_REPLY,
    FOLLOW_UP_FALLBACK,
    UNHAPPY,
    clean_text,
    grumble,
)
from .telegram import TelegramAPI, TelegramError

LOGGER = logging.getLogger("burchometr")
COMMAND = re.compile(r"/grumble(?:@(?P<target>[a-zA-Z0-9_]+))?", re.IGNORECASE)
ADDRESSED_COMMAND = re.compile(r"(?<!\S)/[a-zA-Z0-9_]+@([a-zA-Z0-9_]+)\b")
SENSITIVE_ENTITIES = ("url", "text_link", "phone_number", "email", "mention")
OPENAI_EXCLUDED_ENTITIES = ("text_mention", "blockquote", "expandable_blockquote")
LINK_ENTITIES = ("url", "text_link", "email")
MENTION = re.compile(r"@[a-zA-Z0-9_]{1,32}")
USERNAME_NEIGHBOR = re.compile(r"[a-zA-Z0-9_@]")
DIRECT_WINDOW_SECONDS = 60
MAX_DIRECT_REPLIES = 3
CONTEXT_TTL_SECONDS = 20 * 60
MAX_CONTEXTS_PER_CHAT = 32


def topic_id(message: dict[str, Any]) -> int | None:
    thread = message.get("message_thread_id")
    if message.get("is_topic_message") is True and type(thread) is int:
        return thread
    return None


def mentioned_username(encoded: bytes, offset: int, length: int) -> str | None:
    # Telegram counts UTF-16 code units, even if an emoji occupies two units.
    start, end = 2 * offset, 2 * (offset + length)
    mention = encoded[start:end].decode("utf-16-le", errors="replace")
    before = encoded[max(0, start - 2) : start].decode("utf-16-le", errors="replace")
    after = encoded[end : end + 2].decode("utf-16-le", errors="replace")
    if (
        MENTION.fullmatch(mention)
        and not USERNAME_NEIGHBOR.fullmatch(before)
        and not USERNAME_NEIGHBOR.fullmatch(after)
    ):
        return mention[1:].casefold()
    return None


@dataclass(frozen=True)
class Message:
    chat_id: int
    message_id: int
    thread_id: int | None
    author_id: int | None
    text: str
    sensitive_ranges: list[tuple[int, int]]
    openai_excluded_ranges: list[tuple[int, int]]
    exclude_from_openai: bool
    mentioned_usernames: frozenset[str]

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
        mentioned_usernames = set()
        exclude_from_openai = (
            "forward_origin" in message
            or "forward_date" in message
            or message.get("is_automatic_forward") is True
        )
        if isinstance(entities, list):
            encoded = text.encode("utf-16-le", errors="surrogatepass")
            text_units = len(encoded) // 2
            mentions = []
            links = []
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
                if entity_type == "mention":
                    mentions.append((offset, length))
                elif entity_type in LINK_ENTITIES:
                    links.append((offset, length))
            for offset, length in mentions:
                if any(
                    offset < start + size and start < offset + length
                    for start, size in links
                ):
                    continue
                username = mentioned_username(encoded, offset, length)
                if username is not None:
                    mentioned_usernames.add(username)
        author_id = sender.get("id")
        return cls(
            chat_id,
            message_id,
            topic_id(message),
            author_id if type(author_id) is int and author_id > 0 else None,
            text,
            ranges,
            excluded_ranges,
            exclude_from_openai,
            frozenset(mentioned_usernames),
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
class ConversationTopic:
    text: str
    author_id: int | None
    # Branches share aliases. The fixed TTL and direct reply budget bound the map.
    aliases: dict[int, str] = field(default_factory=dict)

    def participant(self, user_id: int | None) -> str | None:
        if user_id is None:
            return None
        if user_id not in self.aliases:
            self.aliases[user_id] = f"participant_{len(self.aliases) + 1}"
        return self.aliases[user_id]


@dataclass(frozen=True)
class Conversation:
    topic: ConversationTopic
    previous_reply: str
    previous_addressee: str | None
    thread_id: int | None
    expires_at: float


@dataclass
class GroupState:
    seen_messages: set[int] = field(default_factory=set)
    last_reply: float | None = None
    replies: deque[float] = field(default_factory=deque)
    direct_replies: deque[float] = field(default_factory=deque)
    conversations: OrderedDict[int, Conversation] = field(default_factory=OrderedDict)

    def reply_skip_reason(
        self, now: float, policy: GroupPolicy
    ) -> Literal["cooldown", "reply_limit"] | None:
        while self.replies and now - self.replies[0] >= policy.window_seconds:
            self.replies.popleft()
        if (
            self.last_reply is not None
            and now - self.last_reply < policy.cooldown_seconds
        ):
            return "cooldown"
        if len(self.replies) >= policy.max_replies:
            return "reply_limit"
        return None

    def record_send(self, now: float) -> None:
        self.last_reply = now
        self.replies.append(now)

    def can_reply_directly(self, now: float) -> bool:
        while (
            self.direct_replies
            and now - self.direct_replies[0] >= DIRECT_WINDOW_SECONDS
        ):
            self.direct_replies.popleft()
        return len(self.direct_replies) < MAX_DIRECT_REPLIES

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
        if message is None:
            LOGGER.debug("update_skipped reason=message_filter")
            return
        LOGGER.debug("text_update_received")
        if message.chat_id not in self.groups:
            LOGGER.debug("update_skipped reason=group_not_allowed")
            return
        update_id = update["update_id"]
        if update_id in self.seen_updates:
            LOGGER.debug("update_skipped reason=duplicate_update")
            return
        self.seen_updates.add(update_id)
        state = self.state[message.chat_id]
        if message.message_id in state.seen_messages:
            LOGGER.debug("update_skipped reason=duplicate_message")
            return
        state.seen_messages.add(message.message_id)

        text = message.text.strip()
        first_word = text.split(maxsplit=1)[0]
        command = COMMAND.fullmatch(first_word)
        if command:
            target = command["target"]
            if target and target.casefold() != self.username:
                LOGGER.debug("update_skipped reason=other_bot_command")
                return
        elif first_word.startswith("/") or any(
            target.casefold() != self.username
            for target in ADDRESSED_COMMAND.findall(text)
        ):
            LOGGER.debug("update_skipped reason=unsupported_or_other_bot_command")
            return

        if not command:
            previous_id = self._reply_to_bot(update["message"], message)
            mentioned = self.username in message.mentioned_usernames
            if previous_id is not None or mentioned:
                LOGGER.debug("route_selected route=direct")
                self._direct(message, state, previous_id, mentioned=mentioned)
                return

        LOGGER.debug("route_selected route=%s", "command" if command else "initiative")
        policy = self.groups[message.chat_id]
        skip_reason = state.reply_skip_reason(self.clock(), policy)
        if skip_reason is not None:
            LOGGER.debug("update_skipped reason=%s", skip_reason)
            return
        draw = None if command else self.draw()
        if draw is not None and draw >= policy.unhappy_probability:
            LOGGER.debug("update_skipped reason=probability")
            return

        source, analysis = self._analyze(message, command=bool(command))

        if draw is not None:
            unhappy = (
                analysis.unhappy if analysis is not None else bool(UNHAPPY.search(text))
            )
            probability = (
                policy.unhappy_probability if unhappy else policy.normal_probability
            )
            if draw >= probability:
                LOGGER.debug("update_skipped reason=probability")
                return
        reply, topic = self._start_reply(message, source, analysis)
        try:
            self._send_with_context(message, state, reply, topic)
        finally:
            # A timeout can hide a successful send. Budget it conservatively.
            state.record_send(self.clock())

    def _analyze(
        self, message: Message, *, command: bool = False
    ) -> tuple[str, Analysis | None]:
        if self.openai is None:
            return "", None
        source = message.openai_source(command=command)
        if not source:
            LOGGER.debug("openai_skipped reason=no_eligible_text")
            return "", None
        return source, self.openai.analyze(source)

    def _start_reply(
        self, message: Message, source: str, analysis: Analysis | None
    ) -> tuple[str, ConversationTopic]:
        topic = ConversationTopic(
            bounded_text(source, MAX_TOPIC_CHARS), message.author_id
        )
        if self.openai is not None and analysis is not None:
            reply = self.openai.generate(
                source, analysis, author=topic.participant(message.author_id)
            )
            if reply is not None:
                LOGGER.debug("reply_selected source=openai")
                return reply, topic
        LOGGER.debug("reply_selected source=local")
        return grumble(message.text, message.sensitive_ranges), topic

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

    def _direct(
        self,
        message: Message,
        state: GroupState,
        previous_id: int | None,
        *,
        mentioned: bool,
    ) -> None:
        now = self.clock()
        if not state.can_reply_directly(now):
            LOGGER.debug("update_skipped reason=direct_limit")
            return
        state.expire_contexts(now)
        context = (
            state.conversations.get(previous_id) if previous_id is not None else None
        )
        topic = None
        expires_at = None
        if context is not None and context.thread_id == message.thread_id:
            topic, expires_at = context.topic, context.expires_at
            answer = self._continue_reply(message, context)
            LOGGER.debug("reply_selected source=%s", "openai" if answer else "local")
            reply = answer or FOLLOW_UP_FALLBACK
        elif mentioned:
            source, analysis = self._analyze(message)
            reply, topic = self._start_reply(message, source, analysis)
        else:
            LOGGER.debug("reply_selected source=local reason=context_missing")
            reply = CONTEXT_LOST_REPLY
        try:
            self._send_with_context(message, state, reply, topic, expires_at=expires_at)
        finally:
            # Direct replies share a budget, including ambiguous sends.
            state.direct_replies.append(self.clock())

    def _continue_reply(self, message: Message, context: Conversation) -> str | None:
        if self.openai is None:
            return None
        source = message.openai_source(limit=MAX_QUESTION_CHARS)
        if not source:
            LOGGER.debug("openai_skipped reason=no_eligible_text")
            return None
        topic = context.topic
        author = topic.participant(message.author_id)
        root_author = topic.participant(topic.author_id)
        current: Utterance = {"text": source, "author": author}
        if author is None or root_author is None or context.previous_addressee is None:
            return self.openai.follow_up(current)
        return self.openai.follow_up(
            current,
            root_topic={"text": topic.text, "author": root_author},
            quoted_reply={
                "text": context.previous_reply,
                "addressee": context.previous_addressee,
            },
        )

    def _send_with_context(
        self,
        message: Message,
        state: GroupState,
        reply: str,
        topic: ConversationTopic | None,
        *,
        expires_at: float | None = None,
    ) -> None:
        sent_id = self._send(message, reply)
        if sent_id is not None and self.bot_id is not None and topic and topic.text:
            now = self.clock()
            previous_reply = bounded_text(clean_text(reply, []), MAX_FOLLOW_UP_CHARS)
            deadline = now + CONTEXT_TTL_SECONDS if expires_at is None else expires_at
            context = Conversation(
                topic,
                previous_reply,
                topic.participant(message.author_id),
                message.thread_id,
                deadline,
            )
            state.remember(sent_id, context, now)

    def _send(self, message: Message, text: str) -> int | None:
        for attempt in range(2):
            try:
                sent_id = self.api.send_reply(
                    message.chat_id, message.message_id, text, message.thread_id
                )
            except TelegramError as error:
                if error.code == 401:
                    LOGGER.warning("send_failed reason=telegram_error status=401")
                    raise
                if error.code != 429:
                    if error.code is None:
                        LOGGER.warning("send_failed reason=transport_or_response")
                    else:
                        LOGGER.warning(
                            "send_failed reason=telegram_error status=%d", error.code
                        )
                    return None
                pause = error.retry_after or 2
                if attempt == 0:
                    LOGGER.warning(
                        "send_retry reason=telegram_rate_limit delay_seconds=%d", pause
                    )
                self.wait(pause)
                if attempt == 1:
                    LOGGER.warning("send_failed reason=telegram_rate_limit status=429")
            else:
                LOGGER.debug("send_succeeded")
                return sent_id
        return None
