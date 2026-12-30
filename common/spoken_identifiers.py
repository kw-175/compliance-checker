"""Normalize identifier spelling without changing the recorded source span."""

import re

_DIGITS = str.maketrans("零〇○洞幺一二两三四五六七八九杠—", "000011223456789--")


def student_id(spelling: str) -> str:
    compact = re.sub(r"[\s，,、]+", "", spelling)
    prefix = re.match("[a-zA-Z]+", compact)
    head = prefix.group() if prefix else ""
    return head + compact[len(head):].translate(_DIGITS).replace("O", "0").replace("o", "0")


# Only convert numbered address components. Leave place names and ambiguous
# abbreviated readings (such as 三百五) unchanged.
_ADDRESS_NUMBER = re.compile(
    r"(?P<number>[零〇幺一二两三四五六七八九十百0-9]+)(?=号|栋|室|单元|楼|层|幢|座|$)"
)


def spoken_address(value: str) -> str:
    def number(match: re.Match) -> str:
        raw = match["number"]
        digits = raw.translate(_DIGITS)
        if digits.isdigit():
            return digits
        if not re.fullmatch(r"(?:[1-9]百)?(?:[1-9]?十[1-9]?|0[1-9])?", digits):
            return raw
        if "百" in digits:
            hundreds, digits = digits.split("百")
            total = int(hundreds) * 100
        else:
            total = 0
        if "十" in digits:
            tens, digits = digits.split("十")
            total += int(tens or 1) * 10
        return str(total + int(digits or 0))

    return _ADDRESS_NUMBER.sub(number, value)
