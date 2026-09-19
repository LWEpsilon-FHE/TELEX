import math
import re

NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
TIME = r"\d{1,2}\s*:\s*\d{2}(?:\s*[ap]\.?m\.?)?"
MIXED = r"[+-]?\d+\s+\d+\s*/\s*\d+"
ANSWER = re.compile(
    rf"(?:{TIME}|{MIXED}|{NUMBER}\s*/\s*{NUMBER}|{NUMBER})",
    re.IGNORECASE,
)
CANDIDATE = re.compile(
    r"(?<![\w.,/:+-])[+-]?(?:\d[\d.,]*|\.\d[\d.,]*)"
    r"(?:[eE]\s*[+-]?\s*[\w.]*)?"
    r"(?:\s+\d+(?=\s*/))?"
    r"(?:\s*[/:]\s*[+-]?[\w.,]*)*"
    r"(?:\s*[ap]\.?m\.?)?(?!\w)",
    re.IGNORECASE,
)
FINAL = re.compile(
    r"####|\b(?:final\s+)?answer\s*(?:is\b\s*:?|:)|\\boxed\s*\{",
    re.IGNORECASE,
)
LATEX_FRACTION = re.compile(
    rf"\\(?:dfrac|frac)\s*\{{\s*({NUMBER})\s*\}}\s*\{{\s*({NUMBER})\s*\}}"
)


def numeric_answer(text):
    if text is None:
        return None
    text = str(text).replace("−", "-").replace("⁄", "/")
    text = LATEX_FRACTION.sub(r"\1/\2", text)
    markers = list(FINAL.finditer(text))
    if markers:
        tail = text[markers[-1].end() :].lstrip(" \t\r\n$£€{(*_`")
        match = CANDIDATE.match(tail)
    else:
        matches = list(CANDIDATE.finditer(text))
        match = matches[-1] if matches else None
    if match is None:
        return None
    token = match.group().rstrip(".,")
    if ANSWER.fullmatch(token) is None:
        return None
    token = token.replace(",", "")
    if ":" in token:
        clock = re.fullmatch(
            r"(\d{1,2})\s*:\s*(\d{2})(?:\s*([ap])\.?m\.?)?", token, re.I
        )
        hour, minute = int(clock[1]), int(clock[2])
        if minute >= 60 or hour >= 24:
            return None
        if clock[3]:
            if not 1 <= hour <= 12:
                return None
            hour = hour % 12 + (12 if clock[3].lower() == "p" else 0)
        return f"{hour:02d}:{minute:02d}"
    try:
        mixed = re.fullmatch(r"([+-]?\d+)\s+(\d+)\s*/\s*(\d+)", token)
        if mixed:
            value = abs(int(mixed[1])) + int(mixed[2]) / int(mixed[3])
            if mixed[1].startswith("-"):
                value = -value
        elif "/" in token:
            numerator, denominator = token.split("/")
            value = float(numerator) / float(denominator)
        else:
            value = float(token)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def answers_equal(prediction, gold):
    return prediction is not None and gold is not None and prediction == gold
