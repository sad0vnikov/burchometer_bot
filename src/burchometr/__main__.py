import argparse
import logging
import os
import re
import signal
import sys
from asyncio import Runner
from collections.abc import Sequence
from contextlib import ExitStack
from time import sleep
from types import FrameType

from .bot import COMMAND, Bot, Message, poll_updates, retry_read
from .config import ConfigError, load_settings
from .openai_analysis import ResponsesAPI
from .telegram import TelegramAPI, TelegramError

LOGGER = logging.getLogger("burchometr")


def request_stop(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def discover_chat_id(api: TelegramAPI, username: str, marker: str) -> int:
    LOGGER.info("Ожидаю в группе команду /grumble для этого бота с кодом проверки.")
    for update in poll_updates(api, sleep):
        message = Message.from_update(update)
        if message is None:
            continue
        words = message.text.split()
        command = COMMAND.fullmatch(words[0])
        if (
            len(words) == 2
            and command
            and (command["target"] or "").casefold() == username.casefold()
            and words[1] == marker
        ):
            return message.chat_id
    raise RuntimeError("Опрос Telegram завершился до получения ID группы.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Telegram-бот «Бурчометр»")
    parser.add_argument(
        "--discover-chat-id", metavar="CODE", help="показать ID одной группы"
    )
    args = parser.parse_args(argv)
    marker = args.discover_chat_id
    if marker is not None and not re.fullmatch(r"[a-zA-Z0-9_-]{8,64}", marker):
        parser.error(
            "код проверки должен содержать 8–64 латинских буквы, цифры, дефисы или _"
        )

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        settings = load_settings(os.environ)
        if not settings.groups and marker is None:
            raise ConfigError(
                "Добавьте хотя бы одну разрешённую группу в BURCHOMETR_GROUPS."
            )
    except ConfigError as error:
        LOGGER.error("%s", error)
        return 2

    api = TelegramAPI(settings.token)
    previous_handler = signal.signal(signal.SIGTERM, request_stop)
    previous_level = LOGGER.level
    LOGGER.setLevel(settings.log_level)
    try:
        username, bot_id = retry_read(api.get_identity, sleep)
        if retry_read(api.webhook_is_set, sleep):
            LOGGER.error(
                "У токена установлен webhook. Для polling сначала отключите его."
            )
            return 1
        if marker is not None:
            print(discover_chat_id(api, username, marker))
        else:
            LOGGER.info(
                "Запущен опрос Telegram. Разрешено групп: %d.",
                len(settings.groups),
            )
            with ExitStack() as stack:
                openai = None
                if settings.openai_api_key:
                    runner = stack.enter_context(Runner())
                    openai = ResponsesAPI(
                        settings.openai_api_key, settings.openai_model, runner
                    )
                Bot(api, settings.groups, username, bot_id=bot_id, openai=openai).run()
    except TelegramError as error:
        LOGGER.error("%s.", error)
        if error.code == 409:
            LOGGER.error(
                "Проверьте webhook и остановите второй процесс с этим токеном."
            )
        elif error.code == 401:
            LOGGER.error("Проверьте runtime-переменную TELEGRAM_BOT_TOKEN.")
        return 1
    except KeyboardInterrupt:
        LOGGER.info("Опрос Telegram остановлен.")
    finally:
        LOGGER.setLevel(previous_level)
        signal.signal(signal.SIGTERM, previous_handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())
