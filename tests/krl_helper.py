"""KRL test helper (notebook 02, P0 Specs; built with P8a ticket 1).

Test-side only, not part of the package. Builds short KUKA programs in the
structure of the real example (not committed): header with `DEF`, the `;FOLD INI`
block, `BAS` tool and base, one `;FOLD` per ply with its tension ACTION, an
absolute `LIN` without E1, speed assignments and `LIN_REL` lines with E1 and E2,
optionally inside a `FOR` loop, then the cut `MsgNotify`, `HALT` and `HomePos`.

Absolute positions are rows (X, Y, Z, A, B, C, E1, E2), the axis order of
`digital_thread.planning.kuka.AXES`.
"""

import numpy as np

HEADER = """\
&ACCESS RVP
&REL 30
&PARAM EDITMASK = *
DEF {name}()

;Built by the KRL test helper
DECL INT N_CYC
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
MsgNotify("Hang Up Fiber, Then push PLAY button")
HALT
"""

FOOTER = """\
ACTION(#STOP_TENSION,0,5000,#STOPONERROR,ERROR_CODE)
;Cut point
MsgNotify("Cut Fiber, Then push PLAY button")
HALT
HomePos ()
END
"""

# Header and footer events, in order (kind as `parse_krl` records them).
HEADER_EVENTS = ["BAS", "ACTION", "INI", "BAS", "BAS", "MsgNotify", "HALT"]
FOOTER_EVENTS = ["ACTION", "MsgNotify", "HALT", "HomePos"]
PLY_EVENTS = ["ACTION"] + ["assign"] * 3  # tension; $VEL_EXTAX, $VEL.CP, $APO.CDIS


def program(body, name="TEST"):
    """Full program text around the body lines (header and footer as above)."""
    return HEADER.format(name=name) + "\n".join(body) + "\n" + FOOTER


def _fields(names, values):
    return ",".join(f"{n} {v:.3f}" for n, v in zip(names, values))


def ply(name, positions, cycles=0, tension=20):
    """Body lines of one ply: an absolute `LIN` to positions[0] (without E1, as
    in the example, so positions[0] must keep the E1 reached so far), then one
    `LIN_REL` per further row (differences of the rows rounded to 0.001).
    With cycles > 0 the `LIN_REL` lines sit in `FOR N_CYC=1 to cycles`."""
    p = np.round(np.asarray(positions, dtype=float), 3)
    x, y, z, a, b, c, _, e2 = p[0]
    lines = [
        f";FOLD {name}",
        f"ACTION(#START_TENSION,{tension},5000,#STOPONERROR,ERROR_CODE)",
        f"LIN {{{_fields('XYZABC', (x, y, z, a, b, c))},E2 {e2:.3f}}} C_DIS",
        "$VEL_EXTAX[1]=50",
        "$VEL.CP=1.0",
        "$APO.CDIS=50",
    ]
    moves = []
    for d in np.diff(p, axis=0):
        names = ["X", "Y", "Z", "A", "E2", "E1"]
        values = [d[0], d[1], d[2], d[3], d[7], d[6]]
        for axis, i in (("B", 4), ("C", 5)):
            if d[i]:
                names.append(axis)
                values.append(d[i])
        moves.append(f"     LIN_REL {{{_fields(names, values)}}} C_DIS")
    if cycles:
        moves = [f"FOR N_CYC=1 to {cycles}", *moves, "ENDFOR"]
    return [*lines, "", *moves, ";ENDFOLD", ""]


def unrolled(positions, cycles=0):
    """The absolute steps a ply of `ply(...)` gives: positions[0], then the
    relative moves once, or `cycles` times."""
    p = np.round(np.asarray(positions, dtype=float), 3)
    d = np.diff(p, axis=0)
    if cycles:
        d = np.tile(d, (cycles, 1))
    return np.vstack([p[:1], p[0] + np.cumsum(d, axis=0)])
