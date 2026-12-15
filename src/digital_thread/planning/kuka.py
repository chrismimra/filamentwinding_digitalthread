"""KUKA programs (notebook 02, P8a, P7): KRL text -> absolute positions per step,
and a P7 machine path -> KRL text.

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
of E1 and 5 mm of TCP travel.

`program_text` and `write_program` write a P7 MachinePath as a program in the
structure of the example (P7 Specs, Program): header, hang-up, one `;FOLD` per
path with an absolute `LIN` to the start (no E1) and relative moves, retract and
cut. The machine path of a P5 plan is written with one `;FOLD` per ply and one
comment line per circuit (P5 Specs, Program). The round trip parses them back
with `read_program`.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from digital_thread.planning.plies import CONNECTOR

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


# P7: the program writer --------------------------------------------------------

PROGRAM_HEADER = """\
&ACCESS RVP
&REL 1
&PARAM EDITMASK = *
DEF {name}()

;Generated by digital_thread.planning (notebook 02, P7)
;Start body angle {start:.3f} deg: turn it to the payout roller (E1 = 0) by hand
;FOLD INI
  ;FOLD BASISTECH INI
    GLOBAL INTERRUPT DECL 3 WHEN $STOPMESS==TRUE DO IR_STOPM ( )
    INTERRUPT ON 3
    BAS (#INITMOV,0 )
  ;ENDFOLD (BASISTECH INI)
;ENDFOLD (INI)

ACTION(#RESET_AXIS,1,1,#STOPONERROR,ERROR_CODE)
INIT ()
PTP $POS_ACT

BAS(#TOOL,1)
BAS(#BASE,1)

;Fiber Hang Up Point
LIN {{X {x:.3f},Y {y:.3f},Z {z:.3f},A 0.000,B 0.000,C 0.000,E2 {e2:.3f}}} C_DIS
MsgNotify("Hang Up Fiber, Then push PLAY button")
HALT

"""

PATH_HEADER = """\
;FOLD {fold}
ACTION(#SELECT_SPOOL,'b1111',5000,#STOPONERROR,ERROR_CODE)
ACTION(#START_TENSION,{tension:g},5000,#STOPONERROR,ERROR_CODE)
$VEL_EXTAX[1]={vel_extax:g}
$APO.CDIS=50
$APO.CPTP=50
$VEL.CP={vel_cp:g}
$ACC.CP=10
LIN {{X {x:.3f},Y {y:.3f},Z {z:.3f},A {a:.3f},B 0.000,C 0.000,E2 {e2:.3f}}} C_DIS
"""

PLY_HEADER = """;ENDFOLD

;FOLD {fold}
ACTION(#START_TENSION,{tension:g},5000,#STOPONERROR,ERROR_CODE)
$VEL_EXTAX[1]={vel_extax:g}
$APO.CDIS=50
$APO.CPTP=50
$VEL.CP={vel_cp:g}
$ACC.CP=10
"""

RELATIVE = ("X", "Y", "Z", "A", "E2", "E1")  # the axes of a generated LIN_REL

PROGRAM_FOOTER = """\
;ENDFOLD

ACTION(#STOP_TENSION,0,5000,#STOPONERROR,ERROR_CODE)
ACTION(#SELECT_SPOOL,'b0000',5000,#STOPONERROR,ERROR_CODE)
ACTION(#RESET_AXIS,1,1,#STOPONERROR,ERROR_CODE)
LIN_REL {{X {retract:g}}} C_DIS

;Cut point
MsgNotify("Cut Fiber, Then push PLAY button")
HALT
HomePos ()
END
"""


def program_text(machine_path, name, tension=50, plan=None):
    """The KUKA program (KRL text) of a P7 MachinePath in the structure of the
    example: header (INI, TOOL and BASE 1, the hang-up LIN and HALT), one `;FOLD`
    with the spool and tension ACTIONs and the speeds of the machine path, an
    absolute LIN to the start without E1 (aligned by hand: the start body angle is
    in the header), then one `LIN_REL {X, Y, Z, A, E2, E1} C_DIS` per line, each
    the difference of the rounded absolute positions (3 decimals; no drift), and
    the footer (stop tension, spool reset, RESET_AXIS, the retract `LIN_REL {X}`
    by `machine.json`'s retract to the eye side, cut HALT, HomePos).

    With the P5 `plan` whose path the machine path is of (P5 Specs, Program): one
    `;FOLD` per ply, named by its number, type and angle ("Ply 1 helical ±45°",
    "Ply 2 hoop 88.8°"), each later one with the tension ACTION and the speeds but
    no absolute LIN (the tow runs on, E1 too); inside it one comment line per
    circuit (";Circuit 2 of 12"; a hoop's revolutions are its circuits) and
    ";Connector" before the connector into the ply (its circuit 0). A line
    belongs to the ply and circuit of the path sample it reaches. ValueError for
    a machine path not of the plan's path."""
    m = machine_path.machine
    x, y, z, e2 = m.hang_up
    text = PROGRAM_HEADER.format(
        name=name, start=machine_path.start_body_angle, x=x, y=y, z=z, e2=e2
    )
    p = np.round(machine_path.positions(), 3) + 0.0  # no -0
    speeds = {"vel_extax": machine_path.vel_extax, "vel_cp": machine_path.vel_cp}
    fold = f"{name}_alpha_{np.abs(machine_path.path.alpha[0]):.0f}Deg"
    heads = [None] * len(p)  # per line: (fold or None, comment or None)
    if plan is not None:
        if len(machine_path.path.points) != len(plan.ply):
            raise ValueError("the machine path is not of this plan's path")
        heads = _ply_heads(plan, machine_path.lines)
        fold = heads[0][0]
    x, y, z, a, _, _, _, e2 = p[0]
    text += PATH_HEADER.format(
        fold=fold, tension=tension, x=x, y=y, z=z, a=a, e2=e2, **speeds
    )
    if heads[0] is not None and heads[0][1]:
        # The first circuit's comment before its start (the LIN above).
        lines = text.splitlines(keepends=True)
        lines.insert(-1, f";{heads[0][1]}\n")
        text = "".join(lines)
    order = [AXES.index(k) for k in RELATIVE]
    for d, head in zip(np.round(np.diff(p, axis=0)[:, order], 3) + 0.0, heads[1:]):
        if head is not None:
            if head[0]:
                text += PLY_HEADER.format(fold=head[0], tension=tension, **speeds)
            text += f";{head[1]}\n"
        fields = ",".join(f"{k} {v:.3f}" for k, v in zip(RELATIVE, d, strict=True))
        text += f"     LIN_REL {{{fields}}} C_DIS\n"
    # The retract moves the head away from the mandrel, to the eye side.
    return text + PROGRAM_FOOTER.format(retract=m.eye_side * m.retract + 0.0)


def _ply_heads(plan, lines):
    """Per program line (the path samples `lines` it reaches): None, or the new
    fold (or None) and the comment (or None) written before it."""
    keys = np.column_stack(
        [plan.ply[lines], plan.circuit[lines], plan.role[lines] == CONNECTOR]
    ).tolist()
    heads, before = [], None
    for key in keys:
        k, c, joining = key
        if key == before:
            heads.append(None)
            continue
        fold = plan.ply_name(k) if before is None or k != before[0] else None
        comment = "Connector" if joining else f"Circuit {c + 1} of {plan.circuits[k]}"
        heads.append((fold, comment))
        before = key
    return heads


def write_program(machine_path, file, name, tension=50, plan=None):
    """Write the program of `program_text` as `<name>.src` into the folder `file`
    (or to the file `file` if it has a suffix); returns its path. ANSI text. With
    the P5 `plan` the machine path is of: one `;FOLD` per ply and one comment line
    per circuit (`program_text`)."""
    path = Path(file)
    if not path.suffix:
        path = path / f"{name}.src"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(program_text(machine_path, name, tension, plan), encoding="latin-1")
    return path
