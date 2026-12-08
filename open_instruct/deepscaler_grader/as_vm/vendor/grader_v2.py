"""Versioned final-answer scoring for the Reinforce-Ada dataset.

Run ``grade_response_v2`` in an isolated worker with a parent-enforced deadline.
Math-Verify's internal signal timers are disabled on this path. A comparator
that explicitly raises a timeout returns ``unresolved/grader_timeout``. Caller
infrastructure errors and parent deadlines are handled outside this callable.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, verify
from math_verify.errors import TimeoutException as MathVerifyTimeout
from sympy import Expr, FiniteSet, Interval, Rational, Symbol, Tuple, simplify

from as_vm.vendor.grader_v2_structured import (
    cake_allocation,
    calculator_path,
    expression_pair_parts,
    extract_labeled_box_group,
    parse_structure,
    rank_permutation,
)

GRADER_VERSION = "as_vm_v2.11"
GradeStatus = Literal["correct", "wrong", "missing_final", "unresolved", "invalid_reference"]
AnswerKind = Literal[
    "symbolic",
    "number",
    "multiple_choice",
    "quantity",
    "ratio",
    "ratio_chain",
    "ordered_tuple",
    "unordered_tuple",
    "finite_set",
    "proposition_indices",
    "linear_function_set",
    "clock_time",
    "positive_integer_pair_family",
    "cosine_zero_pair",
    "expression_pair",
    "unordered_expression_pair",
    "rank_permutation",
    "calculator_path",
    "cake_allocation",
    "audited_forms",
]
_STRUCTURED_KINDS = (
    "ratio_chain",
    "ordered_tuple",
    "unordered_tuple",
    "finite_set",
    "proposition_indices",
    "linear_function_set",
    "clock_time",
)
_MAX_ANSWER_CHARS = 8192
_BOX_COMMAND = re.compile(r"(?<!\\)\\boxed(?![A-Za-z])")
_TEXT_WRAPPER = re.compile(r"\\(?:text|textbf|mathrm)\s*\{([^{}\\]*)\}")
_INTEGER = r"[+-]?[0-9]+"
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
_FRACTION = re.compile(rf"({_INTEGER})\s*/\s*({_INTEGER})")
_LATEX_FRACTION = re.compile(
    rf"([+-]?)\s*\\[dt]?frac\s*\{{\s*({_INTEGER})\s*\}}\s*\{{\s*({_INTEGER})\s*\}}"
)
_IMPLICIT_BINOM_PRODUCT = re.compile(r"(?<=\d)(?:\s|\\[,;! ])*(?=\\binom\s*\{)")
_OPTION_VALUE = re.compile(r"(?:\(([A-Za-z])\)\s*|([A-Za-z])[.:)]\s*|([A-Z])\s+)(.+)", re.DOTALL)
_WORDS = re.compile(r"[A-Za-z]{2,}(?:[ -]+[A-Za-z]+)*")
_PROSE_FORM = re.compile(r"[A-Za-z]{2,}(?:(?:[ -]|, )[A-Za-z]{2,})*")
_MATH_DELIMITERS = re.compile(r"\$|\\[()\[\]]")
_EQUALS = re.compile(r"(?<![\\<>!=])=(?!=)")
_FUNCTION_ANSWER = re.compile(r"[A-Za-z]\s*\(\s*([A-Za-z])\s*\)\s*=\s*(\S.*)", re.DOTALL)
_FUNCTION_RHS_TOKENS = re.compile(r"\\[\\{}]|[{}]|" + _EQUALS.pattern)
_SCALAR_RELATION = re.compile(
    r"[<>≤≥≠≈≃∼∈∉≡]"
    r"|\\(?:ne|neq|le|leq|leqslant|ge|geq|geqslant|lt|gt|in|notin|"
    r"approx|simeq|sim|equiv|propto|to|rightarrow)(?![A-Za-z])"
)
_SINGLE_NAME = re.compile(r"([A-Za-z])(?:_(?:\{[0-9A-Za-z]+\}|[0-9A-Za-z]))?")
_UNIT_SCALES = {
    "m": ("length", Fraction(1)),
    "cm": ("length", Fraction(1, 100)),
    "mm": ("length", Fraction(1, 1000)),
    "km": ("length", Fraction(1000)),
    "m^2": ("area", Fraction(1)),
    "cm^2": ("area", Fraction(1, 10_000)),
    "m^3": ("volume", Fraction(1)),
    "dm^3": ("volume", Fraction(1, 1000)),
    "cm^3": ("volume", Fraction(1, 1_000_000)),
    "L": ("volume", Fraction(1, 1000)),
    "l": ("volume", Fraction(1, 1000)),
    "s": ("time", Fraction(1)),
    "min": ("time", Fraction(60)),
    "h": ("time", Fraction(3600)),
}
_UNIT_ALIASES = {
    **{key: key for key in _UNIT_SCALES},
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "second": "s",
    "seconds": "s",
    "sec": "s",
    "secs": "s",
    "minute": "min",
    "minutes": "min",
    "mins": "min",
    "hour": "h",
    "hours": "h",
    "square centimeter": "cm^2",
    "square centimeters": "cm^2",
    "square centimetre": "cm^2",
    "square centimetres": "cm^2",
    "cubic decimeter": "dm^3",
    "cubic decimeters": "dm^3",
    "cubic decimetre": "dm^3",
    "cubic decimetres": "dm^3",
    "liter": "L",
    "liters": "L",
    "litre": "L",
    "litres": "L",
}
_UNIT_SUFFIX = re.compile(
    r"(.+?)([A-Za-z]+(?: [A-Za-z]+)*(?:\s*\^\s*(?:\{[23]\}|[23])|[²³])?)",
    re.DOTALL,
)
_PRESENTATION_SPACING = re.compile(r"\\(?:left\b|right\b|displaystyle\b|[,;! ])|[\s~]")
_INTEGER_DOMAIN = r"(?:\\mathbb\{Z\}|ℤ)"
_HALF_PI = r"(?:\\pi/2|\\[dt]?frac\{\\pi\}\{2\})"
_COSINE_ZERO_PAIR = re.compile(
    rf"(?P<opening>\()?(?P<fixed>[^,()]+),[+-]?{_HALF_PI}"
    rf"(?:[+-](?:(?P<leading>[kmn])\\pi|\\pi(?P<trailing>[kmn])))?(?(opening)\))"
    rf"(?:(?:[,;](?:for)?|for)(?P<integer>[kmn])(?:\\in|∈){_INTEGER_DOMAIN}"
    r"|[,;]?forinteger(?P<text_integer>[kmn]))?"
)
_LATEX = (
    LatexExtractionConfig(
        boxed_match_priority=-1,
        normalization_config=NormalizationConfig(
            units=False, malformed_operators=True, boxed="none", equations=False
        ),
    ),
)


@dataclass(frozen=True)
class AnswerReference:
    answer: str
    kind: AnswerKind = "symbolic"
    options: Mapping[str, str] | None = None
    solution_status: Literal["verified", "ambiguous", "invalid"] = "verified"
    unit: str | None = None
    absolute_tolerance: str | None = None
    expression_labels: tuple[str, ...] | list[str] = ()
    component_labels: tuple[str, ...] | list[str] = ()
    component_box_labels: tuple[tuple[str, ...], ...] | list[list[str]] = ()
    equivalent_forms: tuple[str, ...] | list[str] = ()
    incorrect_forms: tuple[str, ...] | list[str] = ()
    incomplete_forms: tuple[str, ...] | list[str] = ()
    case_insensitive_text_forms: bool = False
    path_operand: int | None = None


@dataclass(frozen=True)
class GradeResult:
    status: GradeStatus
    reason: str
    answer: str | None = None

    @property
    def correct(self) -> bool:
        return self.status == "correct"


class _MissingFinal(ValueError):
    pass


def _box_body(value: str, opening: int) -> tuple[str, int]:
    cursor, depth = opening + 1, 1
    while cursor < len(value) and depth:
        char = value[cursor]
        if char == "\\" and cursor + 1 < len(value) and value[cursor + 1] in "\\{}":
            cursor += 2
            continue
        depth += int(char == "{") - int(char == "}")
        cursor += 1
    if depth:
        raise _MissingFinal("malformed_final_box")
    return value[opening + 1 : cursor - 1].strip(), cursor


def extract_final_box(response: str) -> str:
    """Read the last boxed command without falling back to an earlier answer."""
    answer = None
    cursor = 0
    while box := _BOX_COMMAND.search(response, cursor):
        start = box.end()
        while start < len(response) and response[start].isspace():
            start += 1
        cursor = start
        answer = None
        if start == len(response) or response[start] != "{":
            continue
        answer, cursor = _box_body(response, start)
    if answer is None:
        reason = "malformed_final_box" if cursor else "no_boxed_answer"
        raise _MissingFinal(reason)
    if not answer:
        raise _MissingFinal("empty_final_box")
    return answer


def extract_grading_answer(response: str, reference: str | AnswerReference) -> str:
    """Extract the exact answer span used for a subsequent grade or replay cache key."""
    answer = extract_final_box(response)
    if isinstance(reference, AnswerReference) and reference.component_box_labels:
        group = (
            _extract_expression_boxes(response, reference)
            if reference.kind == "expression_pair"
            else extract_labeled_box_group(
                response, reference.component_labels, reference.component_box_labels
            )
        )
        if group is not None:
            return group
    return answer


def _extract_expression_boxes(response: str, reference: AnswerReference) -> str | None:
    """Join two final, explicitly labeled neighboring boxes without editing their math."""
    tail = response[-_MAX_ANSWER_CHARS:]
    matches = list(_BOX_COMMAND.finditer(tail))
    if len(matches) < 2:
        return None
    first, second = matches[-2:]
    first_open = re.match(r"\s*\{", tail[first.end() :])
    second_open = re.match(r"\s*\{", tail[second.end() :])
    if first_open is None or second_open is None:
        return None
    left, left_end = _box_body(tail, first.end() + first_open.end() - 1)
    right, right_end = _box_body(tail, second.end() + second_open.end() - 1)
    if left_end > second.start() or not re.fullmatch(
        r"[\s$.*]*(?:<\|im_end\|>)?\s*", tail[right_end:]
    ):
        return None
    labels_by_alias = {
        alias.casefold(): label
        for label, aliases in zip(reference.component_labels, reference.component_box_labels, strict=True)
        for alias in (label, *aliases)
    }
    pattern = "|".join(map(re.escape, sorted(labels_by_alias, key=len, reverse=True)))
    caption = rf"({pattern})(?:[\s*]+of\s+\$[^$\r\n]{{1,240}}\$\s+is)?[\s$*:=]*"
    prefix = re.search(
        rf"(?:^|\n)[ \t]*(?:[-+][ \t]+)?[ *]*(?:the[ \t]+)?{caption}$",
        tail[: first.start()],
        re.IGNORECASE,
    )
    middle = re.fullmatch(
        rf"[\s$*;,\-]*{caption}", tail[left_end : second.start()], re.IGNORECASE
    )
    if prefix is None or middle is None:
        return None
    first_label, second_label = (labels_by_alias[m[1].casefold()] for m in (prefix, middle))
    if first_label == second_label:
        return None
    return f"{first_label}={left}, {second_label}={right}"


def _unwrap_math(value: str) -> str:
    value = value.strip()
    for opening, closing in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if (
            len(value) > len(opening) + len(closing)
            and value.startswith(opening)
            and value.endswith(closing)
        ):
            return value[len(opening) : -len(closing)].strip()
    return value


def _option_text(value: str) -> str:
    value = _unwrap_math(value)
    # Handle text formatting around a choice letter/value without scanning prose.
    while (unwrapped := _TEXT_WRAPPER.sub(r"\1", value)) != value:
        value = unwrapped
    for spacing in (r"\,", r"\;", r"\ "):
        value = value.replace(spacing, " ")
    return " ".join(value.split())


def _presentation_key(value: str) -> str:
    value = _option_text(value).replace(r"\rightarrow", r"\to")
    value = re.sub(r"\\[dt]frac(?![A-Za-z])", r"\\frac", value)
    value = re.sub(
        r"\\operatorname\s*\{\s*(?:arctan|arctg)\s*\}|\\arctg(?![A-Za-z])", r"\\arctan", value
    )
    value = re.sub(r"([_^])\s*\{\s*([A-Za-z0-9])\s*\}", r"\1\2", value)
    return _PRESENTATION_SPACING.sub("", value)


def _verified_form_key(value: str, reference: AnswerReference) -> str:
    """Normalize presentation of complete, independently checked answer forms."""
    value = _option_text(value).replace("−", "-")
    # Keep an unbraced single-digit log base separate from a numeric argument.
    value = re.sub(r"\\log_(\d)\s+(?=\d)", r"\\log_{\1}\\,", value)
    if reference.case_insensitive_text_forms:
        prose = re.sub(r"\s*,\s*", ", ", value)
        if _PROSE_FORM.fullmatch(prose):
            return prose.casefold()
    if re.search(r"(?<=\d)\s+(?=\d)", value):
        return ""
    value = re.sub(r"\\(?:cdots|ldots|dots)(?![A-Za-z])|⋯|…", "...", value)
    value = re.sub(r"\^\s*\{\s*([0-9]+)\s*\}", r"^\1", value)
    value = re.sub(r"(?<=\d)\s*(?:\\cdot|\*)\s*(?=[A-Za-z])", "", value)
    return _presentation_key(value)


def _candidate_body(
    answer: str, labels: tuple[str, ...] | list[str], *, approximate_quantity: bool = False
) -> str:
    value = _unwrap_math(answer)
    allowed = {_presentation_key(label) for label in labels}
    while value:
        # Nested presentation can wrap the entire answer or the entire RHS of
        # a single trusted label. Preserve every token inside that payload.
        if box := _BOX_COMMAND.match(value):
            suffix = value[box.end() :].lstrip()
            if not suffix.startswith("{"):
                raise _MissingFinal("nested_final_box")
            nested, end = _box_body(suffix, 0)
            if end != len(suffix):
                raise _MissingFinal("nested_final_box")
            value = _unwrap_math(nested)
            continue
        if allowed:
            equals = _unbraced_equals(value)
            if len(equals) == 1 and _presentation_key(value[: equals[0]]) in allowed:
                value = _unwrap_math(value[equals[0] + 1 :])
                allowed.clear()
                continue
            if approximate_quantity and not equals:
                parts = re.split(r"\\approx(?![A-Za-z])|≈", value)
                if len(parts) == 2 and _presentation_key(parts[0]) in allowed:
                    value = _unwrap_math(parts[1])
                    allowed.clear()
                    continue
        break
    if not value:
        raise _MissingFinal("empty_final_box")
    if _BOX_COMMAND.search(value):
        raise _MissingFinal("nested_final_box")
    return value


def _number(value: str) -> Fraction | None:
    value = _unwrap_math(value).replace("−", "-")
    try:
        if match := _LATEX_FRACTION.fullmatch(value):
            sign, numerator, denominator = match.groups()
            return (-1 if sign == "-" else 1) * Fraction(int(numerator), int(denominator))
        if match := _FRACTION.fullmatch(value):
            return Fraction(int(match[1]), int(match[2]))
        if _DECIMAL.fullmatch(value):
            return Fraction(value)
    except (ValueError, ZeroDivisionError):
        pass
    return None


def _ratio(value: str) -> Expr | None:
    value = _option_text(value)
    left, sep, right = value.partition(":")
    if not sep:
        return _finite_number(value)
    a, b = _finite_number(left), _finite_number(right)
    return a / b if a is not None and b else None


def _positive_integer_pair(value: str) -> Fraction | None:
    """Read a whole family with the question's first coordinate n in Z+.

    The typed reference declares the domain of n. Only presentations that
    specify the complete pair, or fix p for the named pair (n,p), match.
    """
    value = _presentation_key(value).replace(r"\{", "{").replace(r"\}", "}")
    if value.startswith("{(n,") and value.endswith("}"):
        match = re.fullmatch(
            r"\{\(n,(.+)\)(?:\\mid|\|)n\\in\\mathbb\{[ZN]\}\^(?:\+|\{\+\})\}", value
        )
        return _number(match[1]) if match else None
    if match := re.fullmatch(r"\(n,p\)suchthatp=(.+)", value):
        return _number(match[1])
    match = re.fullmatch(
        r"(?:\(n,p\)=|[Aa]llpairs)?\(n,(.+?)\)"
        r"(?:forallpositiveintegersn|foranypositiveintegern|wherenisapositiveinteger"
        rf"|(?:,?forall|,?\\forall)n(?:\\in|∈){_INTEGER_DOMAIN}\^(?:\+|\{{\+\}}))?",
        value,
    )
    return _number(match[1]) if match else None


def _cosine_zero_pair(value: str) -> tuple[Fraction, bool] | None:
    """Read a complete ordered pair with an unrestricted cosine-zero family."""
    value = re.sub(r"\\q(?:quad|uad)(?![A-Za-z])", "", value)
    value = _presentation_key(value).replace("π", r"\pi").replace("−", "-")
    if assignments := re.fullmatch(r"x=([^,]+),y=(.+)", value):
        value = f"{assignments[1]},{assignments[2]}"
    match = _COSINE_ZERO_PAIR.fullmatch(value)
    if match is None:
        return None
    parameter = match["leading"] or match["trailing"]
    declared_integer = match["integer"] or match["text_integer"]
    if declared_integer not in (None, parameter):
        return None
    fixed = _number(match["fixed"])
    return (fixed, parameter is not None) if fixed is not None else None


def _finite_number(value: str) -> Expr | None:
    if (number := _number(value)) is not None:
        return Rational(number.numerator, number.denominator)
    if _unbraced_equals(value) or _SCALAR_RELATION.search(value):
        return None
    parsed = _parse_symbolic(value)
    if not parsed or not isinstance(parsed[0], Expr):
        return None
    number = parsed[0]
    return number if number.is_number and number.is_real and number.is_finite else None


def _grade_quantity(body: str, reference: AnswerReference, answer: str) -> GradeResult:
    expected = _finite_number(reference.answer)
    if expected is None:
        return GradeResult("invalid_reference", "unparseable_gold", answer)
    assert reference.unit is not None
    dimension, scale = _UNIT_SCALES[reference.unit]
    value = re.sub(r"\\q(?:quad|uad)(?![A-Za-z])", " ", body)
    value = _option_text(value).replace("~", " ").strip()
    if _unbraced_equals(value) or _SCALAR_RELATION.search(value):
        return GradeResult("wrong", "unexpected_quantity_relation", answer)
    factor = Fraction(1)
    if match := _UNIT_SUFFIX.fullmatch(value):
        spelling = re.sub(r"\s*\^\s*\{([23])\}", r"^\1", match[2])
        spelling = re.sub(r"\s*\^\s*", "^", spelling).replace("²", "^2").replace("³", "^3")
        unit = _UNIT_ALIASES.get(spelling)
        # Spelled-out names are case-insensitive. Unit symbols retain case.
        if unit is None and spelling.casefold() not in (*_UNIT_SCALES, "sec", "secs", "mins"):
            unit = _UNIT_ALIASES.get(spelling.casefold())
        if unit is None or _UNIT_SCALES[unit][0] != dimension:
            return GradeResult("wrong", "quantity_unit_mismatch", answer)
        factor = _UNIT_SCALES[unit][1] / scale
        value = match[1].strip()
    candidate = _finite_number(value)
    if candidate is None:
        return GradeResult("unresolved", "unparseable_candidate", answer)
    delta = simplify(candidate * Rational(factor.numerator, factor.denominator) - expected)
    tolerance = _number(reference.absolute_tolerance) if reference.absolute_tolerance else None
    matching = (
        delta == 0
        if tolerance is None
        else abs(delta)
        <= Rational(
            tolerance.numerator,
            tolerance.denominator,
        )
    )
    return (
        GradeResult("correct", "quantity_match", answer)
        if matching
        else GradeResult(
            "wrong",
            "quantity_value_mismatch",
            answer,
        )
    )


def _expression_pair(value: str, labels: tuple[str, ...] | list[str]) -> tuple[Expr, Expr] | None:
    parts = expression_pair_parts(value, labels)
    if parts is None:
        return None
    left, right = map(_finite_number, parts)
    return (left, right) if left is not None and right is not None else None


def _parse_symbolic(value: str):
    value = _unwrap_math(value)
    # The underlying LaTeX parser can salvage just the last expression in a
    # failed equation chain. Reject chains before that fallback can run.
    if _MATH_DELIMITERS.search(value) or len(_EQUALS.findall(value)) > 1:
        return []
    # The LaTeX backend reads a binomial juxtaposed with a numeral as addition.
    value = _IMPLICIT_BINOM_PRODUCT.sub(r" \\cdot ", value)
    return parse(
        f"${value}$",
        extraction_config=_LATEX,
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        parsing_timeout=None,
        raise_on_error=True,
    )


def _compare(gold, candidate) -> bool:
    expected, actual = gold[0], candidate[0]
    # Math-Verify's numeric fallback can chop a tiny nonzero difference to
    # zero. Exact rationals (including unevaluated factorials) need an exact
    # comparison even when their magnitude is far below its tolerance.
    if (
        isinstance(expected, Expr)
        and isinstance(actual, Expr)
        and expected.is_rational is True
        and actual.is_rational is True
    ):
        return simplify(expected - actual) == 0
    # A parenthesized pair is often parsed as an interval. Math-Verify may
    # compare its endpoints to an explicit finite set, even in strict mode.
    structures = (FiniteSet, Interval, Tuple)
    gold_structure = next((kind for kind in structures if isinstance(gold[0], kind)), None)
    candidate_structure = next(
        (kind for kind in structures if isinstance(candidate[0], kind)), None
    )
    if gold_structure and candidate_structure and gold_structure != candidate_structure:
        return False
    return verify(gold, candidate, strict=True, timeout_seconds=None, raise_on_error=True)


def _letter(value: str) -> str | None:
    if match := re.fullmatch(r"(?:\(([A-Za-z])\)|([A-Za-z])[.:)]?)", value):
        return (match[1] or match[2]).upper()
    return None


def _choice_key(value: str) -> str:
    value = re.sub(r"\\(?:quad|qquad)(?![A-Za-z])", " ", value)
    value = re.sub(r"\\(?:geqslant|geq|ge)(?![A-Za-z])|>=", "≥", value)
    value = re.sub(r"\\(?:leqslant|leq|le)(?![A-Za-z])|<=", "≤", value)
    return _presentation_key(value)


def _option_equivalent(candidate: str, value: str) -> bool:
    left, right = _option_text(candidate), _option_text(value)
    if _choice_key(left) == _choice_key(right) or (
        _WORDS.fullmatch(left) and left.casefold() == right.casefold()
    ):
        return True
    gold_number, candidate_number = _number(right), _number(left)
    if gold_number is not None:
        return candidate_number is not None and candidate_number == gold_number
    if _WORDS.fullmatch(left) or _WORDS.fullmatch(right):
        return False
    if (
        _SCALAR_RELATION.search(left)
        or _SCALAR_RELATION.search(right)
        or "=" in left
        or "=" in right
    ):
        # An option can itself be a full relation. Require the complete statement
        # after normalizing display syntax, since a parser may drop part of it.
        return False
    gold, parsed = _parse_symbolic(right), _parse_symbolic(left)
    return bool(
        gold
        and parsed
        and (
            not isinstance(gold[0], Expr)
            or not (_unbraced_equals(left) or _SCALAR_RELATION.search(left))
        )
        and _compare(gold, parsed)
    )


def _validated_reference(reference: str | AnswerReference | Mapping) -> AnswerReference:
    if isinstance(reference, str):
        reference = AnswerReference(reference)
    elif isinstance(reference, Mapping):
        reference = AnswerReference(**reference)
    if not isinstance(reference, AnswerReference):
        raise TypeError("invalid_reference_schema")
    if reference.solution_status == "ambiguous":
        raise ValueError("ambiguous_gold")
    if reference.solution_status != "verified":
        raise ValueError("unverified_gold")
    if (
        not isinstance(reference.answer, str)
        or not reference.answer.strip()
        or len(reference.answer) > _MAX_ANSWER_CHARS
        or reference.kind
        not in (
            "symbolic",
            "number",
            "multiple_choice",
            "quantity",
            "ratio",
            "positive_integer_pair_family",
            "cosine_zero_pair",
            "expression_pair",
            "unordered_expression_pair",
            "rank_permutation",
            "calculator_path",
            "cake_allocation",
            "audited_forms",
            *_STRUCTURED_KINDS,
        )
    ):
        raise ValueError("invalid_reference_schema")
    if reference.kind != "multiple_choice" and reference.options is not None:
        raise ValueError("unexpected_options")
    if type(reference.case_insensitive_text_forms) is not bool:
        raise ValueError("invalid_case_insensitive_text_forms")
    for key, labels in (
        ("expression_labels", reference.expression_labels),
        ("component_labels", reference.component_labels),
        ("equivalent_forms", reference.equivalent_forms),
        ("incorrect_forms", reference.incorrect_forms),
        ("incomplete_forms", reference.incomplete_forms),
    ):
        if (
            not isinstance(labels, (tuple, list))
            or len(labels) > 16
            or any(
                not isinstance(label, str) or not label.strip() or len(label) > _MAX_ANSWER_CHARS
                for label in labels
            )
        ):
            raise ValueError(f"invalid_{key}")
    if reference.component_labels and reference.kind not in (
        *_STRUCTURED_KINDS,
        "expression_pair",
        "unordered_expression_pair",
        "rank_permutation",
    ):
        raise ValueError("unexpected_component_labels")
    if reference.kind in ("expression_pair", "unordered_expression_pair") and (
        len(reference.component_labels) != 2 or len(set(reference.component_labels)) != 2
    ):
        raise ValueError("expression_pair_requires_two_labels")
    if reference.kind == "rank_permutation" and (
        len(reference.component_labels) < 2
        or len(set(reference.component_labels)) != len(reference.component_labels)
        or any(not re.fullmatch(r"[A-Z]", label) for label in reference.component_labels)
    ):
        raise ValueError("invalid_rank_labels")
    if reference.kind == "calculator_path":
        if type(reference.path_operand) is not int or reference.path_operand < 2:
            raise ValueError("invalid_calculator_operand")
    elif reference.path_operand is not None:
        raise ValueError("unexpected_calculator_operand")
    if reference.component_box_labels and (
        reference.kind not in ("ordered_tuple", "unordered_tuple", "expression_pair")
        or not isinstance(reference.component_box_labels, (tuple, list))
        or len(reference.component_box_labels) != len(reference.component_labels)
        or any(
            not isinstance(aliases, (tuple, list))
            or len(aliases) > 8
            or any(
                not isinstance(alias, str) or not alias.strip() or len(alias) > 120
                for alias in aliases
            )
            for aliases in reference.component_box_labels
        )
    ):
        raise ValueError("invalid_component_box_labels")
    if reference.kind == "expression_pair" and reference.component_box_labels:
        left, right = (
            {form.casefold() for form in (label, *aliases)}
            for label, aliases in zip(reference.component_labels, reference.component_box_labels, strict=True)
        )
        if left & right:
            raise ValueError("ambiguous_component_box_label")
    if (
        reference.kind == "audited_forms"
        or reference.equivalent_forms
        or reference.incorrect_forms
        or reference.incomplete_forms
    ):
        positives = {
            _verified_form_key(form, reference) for form in reference.equivalent_forms
        }
        negatives = {
            _verified_form_key(form, reference) for form in reference.incorrect_forms
        }
        incomplete = {
            _verified_form_key(form, reference) for form in reference.incomplete_forms
        }
        positives.add(_verified_form_key(reference.answer, reference))
        if (
            "" in positives | negatives | incomplete
            or positives & (negatives | incomplete)
            or negatives & incomplete
        ):
            raise ValueError("invalid_verified_forms")
    if reference.kind == "quantity":
        if not isinstance(reference.unit, str) or reference.unit not in _UNIT_SCALES:
            raise ValueError("invalid_quantity_unit")
        if reference.absolute_tolerance is not None and (
            not isinstance(reference.absolute_tolerance, str)
            or (tolerance := _number(reference.absolute_tolerance)) is None
            or tolerance <= 0
        ):
            raise ValueError("invalid_quantity_tolerance")
    elif reference.unit is not None or reference.absolute_tolerance is not None:
        raise ValueError("unexpected_quantity_metadata")
    return reference


def _gold_option(reference: AnswerReference) -> tuple[str, Mapping[str, str]]:
    options = reference.options
    if (
        not isinstance(options, Mapping)
        or len(options) < 2
        or any(
            not isinstance(label, str)
            or not re.fullmatch(r"[A-Z]", label)
            or not isinstance(value, str)
            or not value.strip()
            or len(value) > _MAX_ANSWER_CHARS
            for label, value in options.items()
        )
    ):
        raise ValueError("invalid_option_map")
    answer = _option_text(reference.answer)
    if (label := _letter(answer)) in options:
        return label, options
    matching = [label for label, value in options.items() if _option_equivalent(answer, value)]
    if len(matching) != 1:
        raise ValueError("ambiguous_or_unknown_gold_option")
    return matching[0], options


def _grade_mc(answer: str, gold_label: str, options: Mapping[str, str]) -> GradeResult:
    choice = _option_text(answer)
    if label := _letter(choice):
        return (
            GradeResult("correct", "option_match", answer)
            if label == gold_label
            else GradeResult("wrong", "option_mismatch", answer)
        )
    if match := _OPTION_VALUE.fullmatch(choice):
        label = (match[1] or match[2] or match[3]).upper()
        if label not in options or not _option_equivalent(match[4], options[label]):
            return GradeResult("wrong", "option_value_conflict", answer)
        return (
            GradeResult("correct", "option_match", answer)
            if label == gold_label
            else GradeResult("wrong", "option_mismatch", answer)
        )
    matching = [label for label, value in options.items() if _option_equivalent(choice, value)]
    if len(matching) > 1:
        return GradeResult("unresolved", "ambiguous_candidate_option_value", answer)
    if matching == [gold_label]:
        return GradeResult("correct", "option_value_match", answer)
    return GradeResult("wrong", "option_mismatch", answer)


def _scalar_body(answer: str, expected: Expr, *, scoped: bool) -> str | None:
    if _SCALAR_RELATION.search(answer):
        return None
    equals = _unbraced_equals(answer)
    if not equals:
        return answer
    if len(equals) != 1 or scoped:
        return None
    index = equals[0]
    lhs, rhs = answer[:index].strip(), answer[index + 1 :].strip()
    symbols = {symbol.name for symbol in expected.free_symbols if isinstance(symbol, Symbol)}
    if match := _SINGLE_NAME.fullmatch(lhs):
        return rhs if match[1] not in symbols else None
    match = _FUNCTION_ANSWER.fullmatch(answer)
    return match[2] if match and symbols == {match[1]} else None


def _grade_rejected_assignment(answer: str, expected, *, scoped: bool) -> GradeResult | None:
    """Classify a mismatching proposed value without crediting an unknown label."""
    equals = _unbraced_equals(answer)
    if len(equals) != 1 or _SCALAR_RELATION.search(answer):
        return None
    index = equals[0]
    rhs = answer[index + 1 :].strip()
    parsed_rhs = _parse_symbolic(rhs)
    if not parsed_rhs or not isinstance(parsed_rhs[0], Expr):
        return None
    if not _compare(expected, parsed_rhs):
        return GradeResult("wrong", "assignment_value_mismatch", answer)
    if not scoped and parsed_rhs[0].is_number:
        lhs = _finite_number(answer[:index].strip())
        if lhs is not None:
            if simplify(lhs - parsed_rhs[0]) == 0:
                return GradeResult("correct", "numeric_identity_match", answer)
            return GradeResult("wrong", "false_numeric_identity", answer)
    return None


def _grade_symbolic(answer: str, gold: str, *, scoped: bool = False) -> GradeResult:
    expected, candidate_number = _number(gold), _number(answer)
    if expected is not None and candidate_number is not None:
        if expected == candidate_number:
            return GradeResult("correct", "numeric_match", answer)
        return GradeResult("wrong", "numeric_mismatch", answer)
    # An atomic word/phrase such as a weekday is compared as a whole literal;
    # no substring, mixed string/LaTeX extraction, or reversal is attempted.
    gold_text, answer_text = _option_text(gold), _option_text(answer)
    if _WORDS.fullmatch(gold_text) and len(gold_text) >= 3:
        if gold_text.casefold() == answer_text.casefold():
            return GradeResult("correct", "literal_match", answer)
        if _WORDS.fullmatch(answer_text):
            return GradeResult("wrong", "literal_mismatch", answer)
        return GradeResult("unresolved", "unparseable_candidate", answer)
    parsed_gold = _parse_symbolic(gold)
    if not parsed_gold:
        return GradeResult("invalid_reference", "unparseable_gold", answer)
    parsed_answer = (
        _scalar_body(answer, parsed_gold[0], scoped=scoped)
        if isinstance(parsed_gold[0], Expr)
        else answer
    )
    if parsed_answer is None:
        result = _grade_rejected_assignment(answer, parsed_gold, scoped=scoped)
        if result is not None:
            return result
    candidate = _parse_symbolic(parsed_answer) if parsed_answer else []
    if not candidate:
        return GradeResult("unresolved", "unparseable_candidate", answer)
    if _compare(parsed_gold, candidate):
        return GradeResult("correct", "symbolic_match", answer)
    return GradeResult("wrong", "symbolic_mismatch", answer)


def _unbraced_equals(value: str) -> list[int]:
    """Distinguish equations from binders such as the lower limit of a sum."""
    depth = 0
    equals = []
    for match in _FUNCTION_RHS_TOKENS.finditer(value):
        token = match[0]
        if token == "=" and depth == 0:
            equals.append(match.start())
        depth += int(token == "{") - int(token == "}")
    return equals


def grade_response_v2(response: str, reference: str | AnswerReference | Mapping) -> GradeResult:
    """Grade one response with the frozen v2 extraction and comparison policy.

    ``missing_final`` means no nonempty well-formed final box. ``wrong`` is a
    completed mismatch. ``unresolved`` covers unsupported candidate syntax,
    ambiguity, comparator errors and explicit grader timeouts. ``invalid_reference``
    identifies unsupported or unverified gold independently of correctness.
    Only ``correct`` earns reward one, subject to the caller's handling of
    unresolved or invalid results.
    """
    try:
        reference = _validated_reference(reference)
    except TypeError:
        return GradeResult("invalid_reference", "invalid_reference_schema")
    except ValueError as exc:
        return GradeResult("invalid_reference", str(exc))
    try:
        answer = extract_grading_answer(response, reference)
    except _MissingFinal as exc:
        return GradeResult("missing_final", str(exc))
    if len(answer) > _MAX_ANSWER_CHARS:
        return GradeResult("unresolved", "answer_too_long")
    try:
        body = _candidate_body(
            answer,
            reference.expression_labels,
            approximate_quantity=reference.kind == "quantity"
            and reference.absolute_tolerance is not None,
        )
    except _MissingFinal as exc:
        return GradeResult("missing_final", str(exc))
    try:
        if reference.kind == "cake_allocation":
            if cake_allocation(reference.answer) is not True:
                return GradeResult("invalid_reference", "invalid_gold_cake_allocation", answer)
            valid = cake_allocation(body)
            if valid is None:
                return GradeResult("unresolved", "unparseable_cake_allocation", answer)
            return GradeResult(
                "correct" if valid else "wrong",
                "valid_cake_allocation" if valid else "invalid_cake_allocation",
                answer,
            )
        if (
            reference.kind == "audited_forms"
            or reference.equivalent_forms
            or reference.incorrect_forms
            or reference.incomplete_forms
        ):
            key = _verified_form_key(body, reference)
            if key and any(
                key == _verified_form_key(form, reference) for form in reference.incomplete_forms
            ):
                return GradeResult("unresolved", "incomplete_answer", answer)
            if key and any(
                key == _verified_form_key(form, reference) for form in reference.incorrect_forms
            ):
                return GradeResult("wrong", "verified_form_mismatch", answer)
            if reference.kind == "audited_forms" or reference.equivalent_forms:
                if key and any(
                    key == _verified_form_key(form, reference)
                    for form in (reference.answer, *reference.equivalent_forms)
                ):
                    return GradeResult("correct", "verified_form_match", answer)
                if reference.kind == "audited_forms":
                    return GradeResult("unresolved", "unsupported_audited_form", answer)
                if "..." in key:
                    # A general symbolic parser can drop ellipses, changing the answer.
                    return GradeResult("unresolved", "unverified_ellipsis_form", answer)
        if reference.kind in ("expression_pair", "unordered_expression_pair"):
            expected_pair = _expression_pair(reference.answer, reference.component_labels)
            if expected_pair is None:
                return GradeResult("invalid_reference", "unparseable_gold", answer)
            actual_pair = _expression_pair(body, reference.component_labels)
            if actual_pair is None:
                return GradeResult("unresolved", "unparseable_candidate", answer)
            x, y = expected_pair
            a, b = actual_pair
            matching = simplify(x - a) == 0 and simplify(y - b) == 0
            if not matching and reference.kind == "unordered_expression_pair":
                matching = simplify(x - b) == 0 and simplify(y - a) == 0
            return GradeResult(
                "correct" if matching else "wrong",
                "expression_pair_match" if matching else "expression_pair_mismatch",
                answer,
            )
        if reference.kind == "rank_permutation":
            gold_order = rank_permutation(reference.answer, reference.component_labels)
            if gold_order is None or len(gold_order) != len(reference.component_labels) or set(
                gold_order
            ) != set(reference.component_labels):
                return GradeResult("invalid_reference", "unparseable_gold", answer)
            order = rank_permutation(body, reference.component_labels)
            if order is None:
                return GradeResult("unresolved", "unparseable_candidate", answer)
            return GradeResult(
                "correct" if order == gold_order else "wrong",
                "rank_order_match" if order == gold_order else "rank_order_mismatch",
                answer,
            )
        if reference.kind == "calculator_path":
            assert reference.path_operand is not None
            gold_path = calculator_path(reference.answer, reference.path_operand)
            if gold_path is None or not gold_path[1] or len(gold_path[0]) < 2:
                return GradeResult("invalid_reference", "unparseable_gold_path", answer)
            attempt = calculator_path(body, reference.path_operand)
            if attempt is None:
                return GradeResult("unresolved", "unparseable_candidate", answer)
            states, valid_steps = attempt
            target = gold_path[0]
            valid = valid_steps and len(states) >= 2 and (states[0], states[-1]) == (
                target[0], target[-1]
            )
            return GradeResult(
                "correct" if valid else "wrong",
                "valid_calculator_path" if valid else "invalid_calculator_path",
                answer,
            )
        if reference.kind in (
            "number",
            "ratio",
            "positive_integer_pair_family",
            "cosine_zero_pair",
            *_STRUCTURED_KINDS,
        ):
            if reference.kind == "number":
                expected, candidate = _number(reference.answer), _number(body)
                reason = "numeric"
            elif reference.kind == "ratio":
                expected, candidate = _ratio(reference.answer), _ratio(body)
                reason = "ratio"
            elif reference.kind == "positive_integer_pair_family":
                expected = _positive_integer_pair(reference.answer)
                candidate = _positive_integer_pair(body)
                reason = "structured"
            elif reference.kind == "cosine_zero_pair":
                expected = _cosine_zero_pair(reference.answer)
                if expected is not None and not expected[1]:
                    expected = None
                candidate = _cosine_zero_pair(body)
                reason = "structured"
            else:
                expected = parse_structure(
                    reference.answer,
                    kind=reference.kind,
                    component_labels=reference.component_labels,
                )
                candidate = parse_structure(
                    body,
                    kind=reference.kind,
                    component_labels=reference.component_labels,
                )
                reason = "structured"
            if expected is None:
                return GradeResult("invalid_reference", "unparseable_gold", answer)
            if candidate is None:
                return GradeResult("unresolved", "unparseable_candidate", answer)
            matching = (
                simplify(candidate - expected) == 0
                if reference.kind == "ratio"
                else candidate == expected
            )
            if matching:
                return GradeResult("correct", f"{reason}_match", answer)
            return GradeResult("wrong", f"{reason}_mismatch", answer)
        if reference.kind == "quantity":
            return _grade_quantity(body, reference, answer)
        if reference.kind == "multiple_choice":
            try:
                label, options = _gold_option(reference)
            except ValueError as exc:
                return GradeResult("invalid_reference", str(exc), answer)
            result = _grade_mc(body, label, options)
        else:
            result = _grade_symbolic(
                body, reference.answer, scoped=bool(reference.expression_labels)
            )
        return GradeResult(result.status, result.reason, answer)
    except MathVerifyTimeout:
        return GradeResult("unresolved", "grader_timeout", answer)
    except Exception:  # noqa: BLE001 - Third-party failures are unresolved, rather than mismatches.
        return GradeResult("unresolved", "comparison_error", answer)
