import re
from random import choice

UNHAPPY = re.compile(
    r"\b(?:бесит|достало|надоело|заело|кошмар|ужас(?:но)?|отвратительно|"
    r"опять\s+(?:сломалось|лежит|упало|тормозит)|"
    r"не\s+(?:работает|устраивает)|сколько\s+можно)\b",
    re.IGNORECASE,
)

# Only interpolate a short number and a unit from this list, never the source text.
SENSITIVE = re.compile(
    r"(?:[a-z][a-z0-9+.-]*://|www\.|[\w.+-]+@|"
    r"(?:[\w-]+\.)+[a-zа-яё]{2,}(?![\w-]))\S*"
    r"|(?<![0-9])\+?[0-9](?:[(). \t\u00a0\u202f-]*[0-9]){6,}(?![0-9])",
    re.IGNORECASE,
)
METRIC = re.compile(
    r"(?<![\w,./+:-])"
    r"(?P<number>[+-]?[0-9]{1,4}(?:[.,][0-9]{1,2})?)"
    r"(?:[ \t\u00a0\u202f]*(?P<unit>%|мс|сек|мин|час|км|гб|мб|"
    r"ms|sec|min|km|gb|mb|s|ч|с)(?![\w/]))?"
    r"(?![\w%]|[.,:/-][0-9])",
    re.IGNORECASE,
)

METRIC_REPLIES = (
    "Уже {metric}. Даже моё ворчание теперь с цифрами.",
    "{metric}. Вот и повод поворчать официально.",
    "Записал в журнал ворчания {metric}. Теперь порядок.",
)
IMAGINARY_REPLIES = (
    "Ну вот, даже железке есть о чём поворчать.",
    "Робот услышал. Дежурное «ну вот» выдал.",
    "Опять у железки повод поворчать. Рабочий день удался.",
)
CONTEXT_LOST_REPLY = "Потерял нить. Память у железки тоже барахлит."
FOLLOW_UP_FALLBACK = "Шестерёнки заело. Вот тебе и искусственный интеллект."


def clean_text(text: str, sensitive_ranges: list[tuple[int, int]]) -> str:
    # Telegram entity offsets count UTF-16 code units, including surrogate pairs.
    encoded = bytearray(text.encode("utf-16-le", errors="surrogatepass"))
    for offset, length in sensitive_ranges:
        start, end = 2 * offset, 2 * (offset + length)
        if 0 <= start < end <= len(encoded):
            encoded[start:end] = b" \x00" * length
    return SENSITIVE.sub(" ", encoded.decode("utf-16-le", errors="replace"))


def format_metric(match: re.Match[str]) -> str:
    number = match["number"]
    unit = match["unit"]
    return f"{number} {unit.lower()}" if unit else number


def grumble(text: str, sensitive_ranges: list[tuple[int, int]]) -> str:
    matches = list(METRIC.finditer(clean_text(text, sensitive_ranges)))
    if not matches:
        return choice(IMAGINARY_REPLIES)
    match = next((candidate for candidate in matches if candidate["unit"]), matches[0])
    return choice(METRIC_REPLIES).format(metric=format_metric(match))
