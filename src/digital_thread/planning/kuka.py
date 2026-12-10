"""KUKA programs (notebook 02, P8a): KRL text -> absolute positions per step.

Package only (not scientific code, no notebook cell). `parse_krl` runs the
program in order, as the controller would, starting from all axes 0:

- absolute `LIN {...}` sets the fields it gives and keeps the others (the
  example's LINs give X, Y, Z, A, B, C, E2 and so keep E1);
- `LIN_REL {...}` adds the fields it gives; missing fields count as 0;
- `FOR <var>=<int> TO <int> ... ENDFOR` is unrolled; an empty body gives no steps;
- `;FOLD <name>` ... `;ENDFOLD` mark plies and layers; each step carries the name
  of its innermost open fold (None outside any fold);
- `ACTION(...)`, `HALT`, `$...=` assignments, `MsgNotify(...)`, `HomePos ()`,
  `BAS(...)` and `INIT ()` are events at the current step, without motion;
- header lines (`&...`, `DEF`, `DECL`, `INTERRUPT`, `PTP $POS_ACT`, `END`),
  comments and `C_DIS` are ignored;
- anything else raises `KRLError` naming the line.

P8a's viewer plays the result, split by `substeps` into sub-steps of at most 5 deg
of E1 and 5 mm of TCP travel; P7's round trip parses its generated programs back.
"""

import re
from dataclasses import dataclass

import numpy as np

AXES = ("X", "Y", "Z", "A", "B", "C", "E1", "E2")

_I = re.IGNORECASE
_MOTION = re.compile(r"(LIN_REL|LIN)\s*\{(.*)\}\s*(C_DIS)?", _I)
_FIELD = re.compile(r"\s*([A-Z]\w*)\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:E[-+]?\d+)?)\s*", _I)
_FOR = re.compile(r"FOR\s+\w+\s*=\s*([-+]?\d+)\s+TO\s+([-+]?\d+)", _I)
_ENDFOR = re.compile(r"ENDFOR", _I)
_FOLD = re.compile(r";\s*FOLD\b\s*(.*)", _I)
_ENDFOLD = re.compile(r";\s*ENDFOLD\b.*", _I)
_IGNORED = re.compile(
    r"&.*|DEF\b.*|DECL\b.*|(GLOBAL\s+)?INTERRUPT\b.*|PTP\s+\$POS_ACT|END", _I
)
_EVENTS = [
    ("ACTION", re.compile(r"ACTION\s*\(.*\)", _I)),
    ("HALT", re.compile(r"HALT", _I)),
    ("MsgNotify", re.compile(r"MsgNotify\s*\(.*\)", _I)),
    ("HomePos", re.compile(r"HomePos\s*\(\s*\)", _I)),
    ("BAS", re.compile(r"BAS\s*\(.*\)", _I)),
    ("INI", re.compile(r"INIT\s*\(\s*\)", _I)),
    ("assign", re.compile(r"\$[\w.\[\]]+\s*=.*", _I)),
]


class KRLError(ValueError):
    """A statement the parser does not know; the message starts with its line."""


@dataclass(frozen=True)
class Event:
    kind: str  # ACTION, HALT, MsgNotify, HomePos, BAS, INI or assign ($... = ...)
    text: str  # the statement as written, without comment
    line: int  # 1-based source line
    step: int  # index of the step it follows; -1 before the first move (all axes 0)


@dataclass
class Program:
    """A parsed KUKA program: one row per motion step, axes in `AXES` order."""

    positions: np.ndarray  # (n, 8) absolute X, Y, Z (mm), A, B, C, E1, E2 (deg)
    folds: list  # (n,) innermost open ;FOLD name per step, or None
    lines: np.ndarray  # (n,) 1-based source line of each step's motion statement
    events: list  # Event, in program order

    def __len__(self):
        return len(self.positions)

    def axis(self, name):
        """(n,) absolute values of one axis, e.g. `program.axis("E1")`."""
        return self.positions[:, AXES.index(name)]


def _strip_comment(s):
    """The statement without a trailing `; comment` (quotes respected)."""
    quote = None
    for i, ch in enumerate(s):
        if quote:
            quote = None if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch == ";":
            return s[:i].rstrip()
    return s


def _fields(body, line):
    out = {}
    for part in body.split(","):
        m = _FIELD.fullmatch(part)
        name = m and m.group(1).upper()
        if name not in AXES:
            raise KRLError(f"line {line}: unknown axis field {part.strip()!r}")
        out[AXES.index(name)] = float(m.group(2))
    return out


def parse_krl(text):
    """Run the KRL program `text` and return its absolute positions per step."""
    source = [(n, s.strip()) for n, s in enumerate(text.splitlines(), start=1)]

    # Match FOR ... ENDFOR before running.
    end_of, open_for = {}, []
    for i, (n, s) in enumerate(source):
        if s.startswith(";"):
            continue
        s = _strip_comment(s)
        if _FOR.fullmatch(s):
            open_for.append(i)
        elif _ENDFOR.fullmatch(s):
            if not open_for:
                raise KRLError(f"line {n}: ENDFOR without FOR")
            end_of[open_for.pop()] = i
    if open_for:
        raise KRLError(f"line {source[open_for[-1]][0]}: FOR without ENDFOR")

    pos = np.zeros(len(AXES))
    positions, folds, lines, events, fold_stack = [], [], [], [], []

    def run(start, stop):
        nonlocal pos
        i = start
        while i < stop:
            n, s = source[i]
            i += 1
            if not s:
                continue
            if s.startswith(";"):
                if m := _FOLD.fullmatch(s):
                    fold_stack.append(m.group(1).split(";")[0].strip())
                elif _ENDFOLD.fullmatch(s):
                    if not fold_stack:
                        raise KRLError(f"line {n}: ENDFOLD without FOLD")
                    fold_stack.pop()
                continue  # other comments
            s = _strip_comment(s)
            if m := _MOTION.fullmatch(s):
                fields = _fields(m.group(2), n)
                pos = pos.copy()
                for k, v in fields.items():
                    pos[k] = pos[k] + v if m.group(1).upper() == "LIN_REL" else v
                positions.append(pos)
                folds.append(fold_stack[-1] if fold_stack else None)
                lines.append(n)
            elif m := _FOR.fullmatch(s):
                end = end_of[i - 1]
                for _ in range(int(m.group(2)) - int(m.group(1)) + 1):
                    run(i, end)
                i = end + 1
            elif _IGNORED.fullmatch(s):
                pass
            else:
                kind = next((k for k, rx in _EVENTS if rx.fullmatch(s)), None)
                if kind is None:
                    raise KRLError(f"line {n}: unknown statement {s!r}")
                events.append(Event(kind, s, n, len(positions) - 1))

    run(0, len(source))
    return Program(
        positions=np.array(positions, dtype=float).reshape(-1, len(AXES)),
        folds=folds,
        lines=np.array(lines, dtype=int),
        events=events,
    )


MAX_E1_STEP = 5.0  # deg of E1 per sub-step
MAX_TCP_STEP = 5.0  # mm of TCP travel per sub-step


def substeps(positions, max_e1=MAX_E1_STEP, max_travel=MAX_TCP_STEP):
    """Split each move of `positions` (n, 8) into sub-steps of at most `max_e1`
    (deg) of E1 and `max_travel` (mm) of TCP travel, linear in all axes as a LIN
    moves them together. Returns the sub-step positions (m, 8) and, per sub-step,
    the index of the program step it moves towards. Sub-step 0 is program step 0;
    the last sub-step of each move is its program position exactly."""
    p = np.asarray(positions, dtype=float).reshape(-1, len(AXES))
    if len(p) == 0:
        return p.copy(), np.zeros(0, dtype=int)
    d = np.diff(p, axis=0)
    e1 = AXES.index("E1")
    n = np.ceil(
        np.maximum(
            np.abs(d[:, e1]) / max_e1, np.linalg.norm(d[:, :3], axis=1) / max_travel
        )
    )
    n = np.maximum(n, 1).astype(int)  # sub-steps per move
    move = np.repeat(np.arange(len(d)), n)  # move of each sub-step after the first
    k = np.arange(len(move)) - np.repeat(np.cumsum(n) - n, n) + 1  # 1 .. n per move
    out = np.vstack([p[:1], p[move] + (k / n[move])[:, None] * d[move]])
    out[np.cumsum(n)] = p[1:]  # exactly the program positions
    return out, np.concatenate([[0], move + 1])


def read_program(source):
    """A Program from a Program or the path of a KRL file (ANSI text)."""
    if isinstance(source, Program):
        return source
    with open(source, encoding="latin-1") as f:
        return parse_krl(f.read())
