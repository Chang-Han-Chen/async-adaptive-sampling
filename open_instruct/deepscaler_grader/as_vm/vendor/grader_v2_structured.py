"""Whole-answer parsing for explicitly typed finite rational collections."""

import re
from collections.abc import Sequence
from fractions import Fraction

_FRAC = re.compile(
    r"([+-]?)\s*\\[dt]?frac\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}"
)
_NUMBER = re.compile(
    r"[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)|[0-9]+\s*/\s*[+-]?[0-9]+)"
)
_LABEL_TEXT = re.compile(r"\\(?:operatorname|mathrm|text)\s*\{\s*([A-Za-z0-9 ]+)\s*\}")
_PARENS = {"(": ")", "[": "]", "{": "}"}
_DEGREES = re.compile(r"\s*(?:\^\s*(?:\{\s*\\circ\s*\}|\\circ)|°)$")
_SEPARATOR = "\x00"
_BOXED_NUMBER = r"\\boxed\s*\{\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*\}"
_DISJUNCTION = re.compile(r"\bor\b|\\(?:lor|vee)(?![A-Za-z])|∨", re.IGNORECASE)


def _clean(value: str) -> str:
    value = value.strip().replace("−", "-")
    for start, stop in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if (
            value.startswith(start)
            and value.endswith(stop)
            and len(value) > len(start) + len(stop)
        ):
            value = value[len(start) : -len(stop)].strip()
            break
    value = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)(?:l|r)?(?![A-Za-z])", "", value)
    value = value.replace(r"\{", "{").replace(r"\}", "}")
    value = re.sub(r"\\in(?![A-Za-z])", "∈", value)
    value = re.sub(
        r"\\text\s*\{\s*(?:and|or)\s*\}", _SEPARATOR, value, flags=re.IGNORECASE
    )
    value = re.sub(r"\b(?:and|or)\b", _SEPARATOR, value, flags=re.IGNORECASE)
    value = re.sub(r"\\q(?:quad|uad)(?![A-Za-z])", _SEPARATOR, value)
    value = re.sub(rf"([,;])\s*(?:{_SEPARATOR}\s*)+", r"\1", value)
    value = re.sub(rf"(?:{_SEPARATOR}\s*)+(?=[,;])", "", value)
    value = re.sub(rf"(?:{_SEPARATOR}\s*)+", ";", value)
    value = re.sub(r"\\[,;!: ]", " ", value)
    return value.strip()


def _parts(value: str) -> list[str] | None:
    stack = []
    parts = []
    start = 0
    for index, char in enumerate(value):
        if char in _PARENS:
            stack.append(_PARENS[char])
        elif char in _PARENS.values():
            if not stack or char != stack.pop():
                return None
        elif char in ",;" and not stack:
            parts.append(value[start:index].strip())
            start = index + 1
    parts.append(value[start:].strip())
    return parts if not stack and all(parts) else None


def _strip_outer(value: str, delimiters: str) -> str:
    if (
        len(value) > 2
        and value[0] in delimiters
        and value[-1] == _PARENS[value[0]]
        and _parts(value[1:-1]) is not None
    ):
        return value[1:-1].strip()
    return value


def _label(value: str) -> str:
    value = _LABEL_TEXT.sub(r"\1", value.strip())
    value = re.sub(r"_\{\s*(\d+)\s*\}", r"_\1", value)
    value = re.sub(r"\\(angle|sin|cos|cot|ctg|tan|tg)(?![A-Za-z]{2})", r"\1", value)
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"^ctg(?=[a-z]$)", "cot", value)
    if re.fullmatch(r"(?:maximum|minimum|max|min)", value, flags=re.IGNORECASE):
        return value.lower()[:3]
    return value


def _number(value: str, *, degrees: bool = False) -> Fraction | None:
    value = _strip_outer(value.strip(), "{(")
    if degrees:
        value = _DEGREES.sub("", value)
    try:
        if match := _FRAC.fullmatch(value):
            sign, numerator, denominator = match.groups()
            return (-1 if sign == "-" else 1) * Fraction(
                int(numerator), int(denominator)
            )
        if _NUMBER.fullmatch(value):
            if "/" in value:
                numerator, denominator = value.split("/")
                return Fraction(int(numerator), int(denominator))
            return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None
    return None


def _ratio_chain(value: str) -> tuple[Fraction, ...] | None:
    value = re.sub(r"\\colon(?![A-Za-z])", ":", value)
    numbers = [_number(part) for part in _strip_outer(value, "(").split(":")]
    positive = [number for number in numbers if number is not None and number > 0]
    if len(positive) < 2 or len(positive) != len(numbers):
        return None
    return tuple(number / positive[0] for number in positive)


def _ordered_parts(
    value: str, labels: tuple[str, ...]
) -> tuple[list[str], tuple[str, ...]] | None:
    if labels:
        value = re.sub(r"\\text\s*\{\s*([A-Za-z ]+?)\s*:\s*\}", r"\1=", value)
        value = re.sub(r"(?<=[A-Za-z])\s*:(?=\s*[-+0-9\\])", "=", value)
    if len(labels) > 1 and value.count("=") == 1:
        left, right = value.split("=")
        if _set_heads_match(left, labels):
            value = right.strip()
    parts = _parts(_strip_outer(value, "(["))
    if not parts:
        return None
    if any("=" in part for part in parts):
        if not labels:
            return None
        assignments = {}
        for part in parts:
            *names, rhs = part.split("=")
            if not names:
                return None
            for name in names:
                label = _label(name)
                if label not in labels or label in assignments:
                    return None
                assignments[label] = rhs.strip()
        if not assignments:
            return None
        present = tuple(label for label in labels if label in assignments)
        parts = [assignments[label] for label in present]
        labels = present
    elif len(parts) != len(labels):
        labels = ()
    return parts, labels


def _ordered(value: str, labels: tuple[str, ...]) -> tuple[Fraction, ...] | None:
    ordered = _ordered_parts(value, labels)
    if ordered is None:
        return None
    parts, labels = ordered
    numbers = tuple(
        _number(part, degrees=bool(labels and labels[index].startswith("angle")))
        for index, part in enumerate(parts)
    )
    return tuple(n for n in numbers if n is not None) if None not in numbers else None


def expression_pair_parts(value: str, labels: Sequence[str]) -> tuple[str, str] | None:
    """Require both complete components before parsing either expression."""
    if _DISJUNCTION.search(value):
        return None
    ordered = _ordered_parts(_clean(value), tuple(map(_label, labels)))
    if ordered is None or len(ordered[0]) != 2:
        return None
    left, right = ordered[0]
    return left, right


def rank_permutation(value: str, labels: Sequence[str]) -> tuple[str, ...] | None:
    """Read either an ordered letter list or a complete letter-to-rank map."""
    if _DISJUNCTION.search(value):
        return None
    value = _clean(value)
    if match := re.fullmatch(
        r"\\begin\{array\}\{[lcr]+\}(.+)\\end\{array\}", value, re.DOTALL
    ):
        value = (
            match[1].strip().removesuffix(r"\\").replace("&", "").replace(r"\\", ",")
        )
    if assignments := _aligned_assignments(value):
        value = assignments
    if "=" not in value:
        letters = _parts(_strip_outer(value, "(["))
        if letters is None or any(
            not re.fullmatch(r"[A-Z]", letter) for letter in letters
        ):
            return None
        return tuple(letters)
    if (ranks := _ordered(value, tuple(labels))) is None:
        return None
    if len(ranks) != len(labels) or set(ranks) != set(range(1, len(labels) + 1)):
        return ()
    return tuple(label for _, label in sorted(zip(ranks, labels, strict=True)))


def calculator_path(value: str, operand: int) -> tuple[tuple[int, ...], bool] | None:
    """Evaluate a full integer path, including every explicitly written operation."""
    if _DISJUNCTION.search(value):
        return None
    value = re.sub(r"\\(?:rightarrow|to)(?![A-Za-z])|→", ";", _clean(value))
    value = re.sub(r"\\(?:times|cdot)(?![A-Za-z])|×", "*", value)
    value = re.sub(r"\\div(?![A-Za-z])|÷", "/", value)
    if (parts := _parts(value)) is None:
        return None
    states = []
    valid = True
    for part in parts:
        if step := re.fullmatch(r"(\d+)\s*([+*/-])\s*(\d+)\s*=\s*(\d+)", part):
            start, operator, amount, target = step.groups()
            start, amount, target = int(start), int(amount), int(target)
            if not states:
                states.append(start)
            consistent = {
                "+": target == start + amount,
                "*": target == start * amount,
                "/": start == target * amount,
            }
            valid &= (
                states[-1] == start
                and amount == operand
                and consistent.get(operator, False)
            )
        elif re.fullmatch(r"\d+", part):
            target = int(part)
            if states:
                start = states[-1]
                valid &= (
                    target in (start + operand, start * operand)
                    or start == target * operand
                )
        else:
            return None
        states.append(target)
    return tuple(states), valid


def cake_allocation(value: str) -> bool | None:
    """Check a complete four-person witness in integer quarter-cake units.

    Four groups must each total nine quarters. Every one-quarter piece must
    have a three-quarter complement, and halves must pair. Together with
    uncut four-quarter cakes this partitions all 36 quarters into nine cakes.
    A numeric amount alone is not a witness. Unknown syntax remains unknown;
    neither prose nor a correctly parsed prefix is salvaged.
    """
    if not isinstance(value, str) or not value.strip() or _DISJUNCTION.search(value):
        return None
    if re.search(r"\\(?:big|Big|bigg|Bigg)(?:l|r)?(?![A-Za-z])", value):
        # These optional size tags are outside this small grammar. In
        # particular, do not let _clean erase a dangling size command.
        return None
    # _clean removes presentation commands. First ensure those commands and
    # their delimiters are actually paired; malformed tags cannot disappear
    # and accidentally leave an accepted numeric allocation.
    stack = []
    tokens = re.finditer(
        r"\\(?:left|right)(?![A-Za-z])\s*(?:\\[{}]|[()[\]{}])"
        r"|\\(?:left|right)(?![A-Za-z])|\\[{}]|[()[\]{}]",
        value,
    )
    for match in tokens:
        token = match[0]
        command = re.fullmatch(r"\\(left|right)\s*(\\[{}]|[()[\]{}])", token)
        controlled = command is not None
        if token.startswith((r"\left", r"\right")) and command is None:
            return None
        delimiter = (command[2] if command else token).removeprefix("\\")
        if command and delimiter in "{}" and not command[2].startswith("\\"):
            return None
        if delimiter in _PARENS:
            if command and command[1] != "left":
                return None
            stack.append((_PARENS[delimiter], controlled))
        elif (
            not stack
            or stack.pop() != (delimiter, controlled)
            or (command and command[1] != "right")
        ):
            return None
    if stack:
        return None
    normalized = _clean(value)
    if (
        _number(normalized) is not None
        or re.fullmatch(
            r"[+-]?\d+\s*\\[dt]?frac\s*\{\s*\d+\s*\}\s*\{\s*[1-9]\d*\s*\}",
            normalized,
        )
        or re.fullmatch(r"(?:[+-]?\d+\s*)?\\[dt]?frac\s*\d\s*[1-9]", normalized)
    ):
        return False
    if normalized in ("()", "[]", "{}"):
        return False
    groups = _parts(normalized)
    if groups is None:
        return None
    # Strip a container only when it contains groups, not when it is itself
    # one person's piece list. This keeps wrong group counts recognizable.
    if len(groups) == 1:
        inside = _strip_outer(normalized, "([{")
        inner_groups = _parts(inside)
        if (
            inside != normalized
            and inner_groups
            and all(
                group in ("()", "[]", "{}") or _strip_outer(group, "([{") != group
                for group in inner_groups
            )
        ):
            groups = inner_groups
    parsed = []
    for group in groups:
        if group in ("()", "[]", "{}"):
            parsed.append(())
            continue
        inside = _strip_outer(group, "([{")
        if inside == group:
            return None
        if not inside:
            parsed.append(())
            continue
        pieces = _parts(inside)
        if pieces is None:
            return None
        numbers = tuple(_number(piece) for piece in pieces)
        if any(number is None for number in numbers):
            return None
        parsed.append(numbers)
    if len(parsed) != 4:
        return False
    counts = {size: 0 for size in range(1, 5)}
    for group in parsed:
        if sum(group) != 9:
            return False
        for number in group:
            if number.denominator != 1 or number not in counts:
                return False
            counts[int(number)] += 1
    return (
        counts[1] == counts[3]
        and counts[2] % 2 == 0
        and counts[4] + counts[1] + counts[2] // 2 == 9
    )


def _set_heads_match(left: str, labels: tuple[str, ...]) -> bool:
    head = _parts(_strip_outer(left.strip(), "("))
    return bool(head and tuple(map(_label, head)) == labels)


def _finite(value: str, labels: tuple[str, ...]) -> frozenset | None:
    value = _strip_outer(value, "{")
    membership = re.fullmatch(r"(.+?)∈(.+)", value, flags=re.DOTALL)
    if membership:
        if not labels or not _set_heads_match(membership[1], labels):
            return None
        value = _strip_outer(membership[2].strip(), "{")
    elif value.count("=") == 1:
        prefix, rhs = value.split("=")
        if labels and _set_heads_match(prefix, labels):
            value = _strip_outer(rhs.strip(), "{")
    parts = _parts(value)
    if not parts:
        return None
    if len(labels) == 1 and any("=" in part for part in parts):
        seen = set()
        values = []
        for part in parts:
            if part.count("=") != 1:
                return None
            lhs, rhs = part.split("=")
            lhs = _label(lhs)
            enumerated = re.fullmatch(re.escape(labels[0]) + r"_[1-9]\d*", lhs)
            if lhs != labels[0] and (not enumerated or lhs in seen):
                return None
            seen.add(lhs)
            values.append(rhs.strip())
        parts = values
    numbers = [_number(part) for part in parts]
    if None not in numbers:
        return frozenset(numbers)
    if len(labels) == 1:
        return None
    if len(labels) > 1 and (single := _ordered(value, labels)) is not None:
        return frozenset((single,))
    # Require an outer delimiter on every tuple. A textual tail or a partial
    # assignment must never be interpreted as an additional element.
    if any(_strip_outer(part, "([") == part for part in parts):
        return None
    tuples = [_ordered(part, labels) for part in parts]
    if None in tuples or len({len(tup) for tup in tuples if tup is not None}) != 1:
        return None
    return frozenset(tuples)


def _clock(value: str) -> tuple[int, int] | None:
    value = re.sub(r"\\text\s*\{\s*([AaPp]\.?[Mm]\.?)\s*\}", r"\1", value)
    value = re.sub(
        r"^([0-9]{1,2})\s*([ap]\.?m\.?)$",
        r"\1:00 \2",
        value,
        flags=re.IGNORECASE,
    )
    match = re.fullmatch(
        r"([0-9]{1,2}):\s*([0-9]{2})(?:\s*([ap])\.?m\.?)?", value, flags=re.IGNORECASE
    )
    if not match:
        return None
    hour, minute = int(match[1]), int(match[2])
    if minute >= 60:
        return None
    if match[3]:
        if not 1 <= hour <= 12:
            return None
        return hour % 12 + 12 * (match[3].lower() == "p"), minute
    return (hour, minute) if hour < 24 else None


def _linear_functions(
    value: str, labels: tuple[str, ...]
) -> frozenset[Fraction] | None:
    if len(labels) != 2 or labels[1] not in ("N", "Q", "R"):
        return None
    parts = _parts(_strip_outer(value, "{"))
    if not parts:
        return None
    f_name, requested_domain = labels
    result = set()
    for part in parts:
        match = re.fullmatch(
            rf"{re.escape(f_name)}\s*\(\s*([a-z])\s*\)\s*=\s*(.+)", part, re.DOTALL
        )
        if not match:
            return None
        arg, rhs = match.groups()
        rhs = re.sub(
            rf"(?:\\text\s*\{{\s*for all\s*\}}|\s+for all)\s*{arg}\s*∈\s*"
            rf"(?:\\mathbb\s*\{{{requested_domain}\}}|{requested_domain})\s*$",
            "",
            rhs,
        ).strip()
        if _number(rhs) == 0:
            result.add(Fraction(0))
            continue
        if not rhs.endswith(arg):
            return None
        coefficient = rhs[: -len(arg)].strip()
        if coefficient in (r"\pm", "±"):
            result.update((Fraction(-1), Fraction(1)))
            continue
        coefficient = re.sub(r"\\cdot\s*$", "", coefficient).strip()
        coefficient = {"": "1", "+": "1", "-": "-1"}.get(coefficient, coefficient)
        number = _number(coefficient)
        if number is None:
            return None
        result.add(number)
    return frozenset(result)


def _layout_text(text: str) -> str:
    text = re.sub(r"\\(?:text|textbf|mathrm)\s*\{([^{}\\]*)\}", r"\1", text)
    text = re.sub(r"\\(?:begin|end)\{(?:aligned|gathered)\}", "", text)
    text = re.sub(r"\\(?:quad|qquad|[,; ])", " ", text).replace("\\\\", "\n")
    text = text.replace("−", "-")
    text = re.sub(r"(?<=\d)\s+(?=\d)", "/", text)
    return re.sub(r"[\s$*&]+", "", text)


def _aligned_assignments(value: str) -> str | None:
    """Recognize a whole aligned block of named assignments."""
    match = re.fullmatch(r"\\begin\{aligned\}(.+)\\end\{aligned\}", value, re.DOTALL)
    if match is None:
        return None
    rows = match[1].strip().removesuffix(r"\\").split(r"\\")
    assignments = []
    for row in rows:
        assignment = re.fullmatch(r"\s*([^=&]+?)\s*&\s*=\s*([^=&]+?)\s*", row)
        if assignment is None:
            return None
        label, body = assignment.groups()
        assignments.append(f"{label}={body.removesuffix(',').strip()}")
    return ", ".join(assignments)


def extract_labeled_box_group(
    response: str, labels: Sequence[str], box_labels: Sequence[Sequence[str]]
) -> str | None:
    """Read a contiguous final group whose labels and complete boxed values are explicit."""
    if len(labels) < 2 or len(box_labels) != len(labels):
        return None
    tail = _layout_text(response[-8192:])
    names = {
        _layout_text(alias).casefold(): label
        for label, aliases in zip(labels, box_labels, strict=True)
        for alias in (label, *aliases)
    }
    names_pattern = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
    pattern = rf"(?<![A-Za-z])({names_pattern})(?:=|:)?(?P<box>{_BOXED_NUMBER})"
    matches = list(re.finditer(pattern, tail, flags=re.IGNORECASE))
    if not matches or matches[-1].start("box") != tail.rfind(r"\boxed"):
        return None
    start = len(matches) - 1
    while start > 0 and re.fullmatch(
        r"[,;.\-]*", tail[matches[start - 1].end() : matches[start].start()]
    ):
        start -= 1
    last_group = matches[start:]
    if any(
        len(match[1]) == 1 and match[1] != names[match[1].casefold()]
        for match in last_group
    ):
        return None
    values = {names[match[1].casefold()]: match[3] for match in last_group}
    if len(last_group) != len(labels) or set(values) != set(labels):
        return None
    return ", ".join(f"{label}={values[label]}" for label in labels)


def parse_structure(
    value: str, *, kind: str, component_labels: Sequence[str] = ()
) -> tuple[Fraction, ...] | frozenset | None:
    """Parse an entire typed answer without substring matching."""
    if kind == "proposition_indices":
        return _proposition_indices(value)
    labels = tuple(map(_label, component_labels))
    normalized = _clean(value)
    if kind == "ratio_chain":
        return _ratio_chain(normalized)
    if kind == "finite_set":
        return _finite(normalized, labels)
    if kind == "clock_time":
        return _clock(normalized)
    if kind == "linear_function_set":
        return _linear_functions(normalized, labels)
    if kind not in ("ordered_tuple", "unordered_tuple"):
        raise ValueError(f"Unknown structured grade kind {kind}")
    if labels and (assignments := _aligned_assignments(normalized)) is not None:
        normalized = assignments
    ordered = _ordered(normalized, labels)
    if ordered is not None and kind == "unordered_tuple":
        return tuple(sorted(ordered))
    return ordered


def _proposition_indices(value: str) -> frozenset[int] | None:
    """Read a full list of single-digit proposition indices in any order."""
    if re.search(r"\bor\b|\\(?:lor|vee)(?![A-Za-z])", value, flags=re.IGNORECASE):
        return None
    value = re.sub(r"\\(?:text|mathrm)\s*\{([^{}\\]+)\}", r"\1", value)
    normalized = _strip_outer(_clean(value), "{([")
    if re.fullmatch(r"[1-9]+", normalized):
        parts = list(normalized)
    else:
        parts = _parts(normalized)
    if not parts or any(not re.fullmatch(r"[1-9]", part) for part in parts):
        return None
    if len(set(parts)) != len(parts):
        return None
    return frozenset(map(int, parts))
