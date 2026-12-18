import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

DEFAULT_OPENAI_MODEL = "gpt-6-luna"
LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


class ConfigError(ValueError):
    """A configuration error safe to display without raw settings."""


@dataclass(frozen=True)
class GroupPolicy:
    normal_probability: float = 0.02
    unhappy_probability: float = 0.25
    cooldown_seconds: int = 180
    window_seconds: int = 3600
    max_replies: int = 3


@dataclass(frozen=True)
class Settings:
    token: str = field(repr=False)
    groups: dict[int, GroupPolicy]
    openai_api_key: str = field(default="", repr=False)
    openai_model: str = DEFAULT_OPENAI_MODEL
    log_level: int = logging.INFO


def _unique_keys(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        if key in result:
            raise ConfigError("В BURCHOMETR_GROUPS повторяется ключ.")
        result[key] = value
    return result


def _group_policy(raw: dict[str, object]) -> GroupPolicy:
    defaults = GroupPolicy()
    if raw.keys() - defaults.__dataclass_fields__.keys():
        raise ConfigError("В BURCHOMETR_GROUPS есть неизвестный параметр группы.")

    def probability(name: str, default: float) -> float:
        value = raw.get(name, default)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ConfigError(f"{name} должен быть числом от 0 до 1.")
        if not 0 <= value <= 1:
            raise ConfigError(f"{name} должен быть числом от 0 до 1.")
        return float(value)

    def integer(name: str, default: int, minimum: int) -> int:
        value = raw.get(name, default)
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ConfigError(f"{name} должен быть целым числом от {minimum}.")
        return value

    normal = probability("normal_probability", defaults.normal_probability)
    unhappy = probability("unhappy_probability", defaults.unhappy_probability)
    if unhappy < normal:
        raise ConfigError(
            "unhappy_probability должен быть не меньше normal_probability."
        )

    return GroupPolicy(
        normal_probability=normal,
        unhappy_probability=unhappy,
        cooldown_seconds=integer("cooldown_seconds", defaults.cooldown_seconds, 0),
        window_seconds=integer("window_seconds", defaults.window_seconds, 1),
        max_replies=integer("max_replies", defaults.max_replies, 1),
    )


def load_settings(environ: Mapping[str, str]) -> Settings:
    token = environ.get("TELEGRAM_BOT_TOKEN", "")
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
        raise ConfigError("Задайте TELEGRAM_BOT_TOKEN с токеном Telegram-бота.")

    raw = environ.get("BURCHOMETR_GROUPS", "{}")
    try:
        groups = json.loads(raw, object_pairs_hook=_unique_keys)
    except ConfigError:
        raise
    except (ValueError, RecursionError):
        raise ConfigError(
            "BURCHOMETR_GROUPS должен быть корректным JSON-объектом."
        ) from None
    if not isinstance(groups, dict):
        raise ConfigError("BURCHOMETR_GROUPS должен быть JSON-объектом с ID групп.")

    policies = {}
    for chat_id, policy in groups.items():
        if not re.fullmatch(r"-[1-9][0-9]{0,15}", chat_id) or int(chat_id) <= -(2**52):
            raise ConfigError(
                "Ключ BURCHOMETR_GROUPS должен быть отрицательным ID группы."
            )
        if not isinstance(policy, dict):
            raise ConfigError(
                "Настройки группы в BURCHOMETR_GROUPS должны быть JSON-объектом."
            )
        policies[int(chat_id)] = _group_policy(policy)
    level = environ.get("BURCHOMETR_LOG_LEVEL", "").strip().upper() or "INFO"
    if level not in LOG_LEVELS:
        raise ConfigError(
            "BURCHOMETR_LOG_LEVEL должен быть DEBUG, INFO, WARNING, ERROR или CRITICAL."
        )
    return Settings(
        token,
        policies,
        openai_api_key=environ.get("OPENAI_API_KEY", "").strip(),
        openai_model=environ.get("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL,
        log_level=LOG_LEVELS[level],
    )
