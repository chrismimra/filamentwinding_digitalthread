# Tow matching (section 6). Production copy of the notebook cell, kept identical
# by the reference test.

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from digital_thread.forward_model import cos_incidence, fibre_frame, wrap_angle
from digital_thread.mapping import flat_coordinates, flatten

SAME_POINT_MM = 1.0  # the pixel that sees the crossing point lies this close to it
MAX_OFF_PLANE_MM = 2.0  # a revolution that never reaches the plane has no crossing
MIN_CHANGE_DEG = 15.0  # new tow over an older one at another angle
SMOOTH_PX = 9  # super-pixels (about 2 mm): smoothing before the change test only
MIN_AREA_MM2 = 40.0  # about one tow width squared; smaller changes are noise
WINDOW_ALONG_MM = 15.0  # measured tow used for the centre line, along the tow
WINDOW_ACROSS_MM = 10.0  # and across it, around the crossing point
MIN_CELLS = 100  # 1 mm2 of measured tow at least, else no measurement
MAX_MATCH_DEG = 20.0  # a measured tow this close in angle is the revolution's tow


@dataclass
class Crossing:
    """Crossing point of a revolution's planned path (plane through camera centre
    and mandrel axis, camera side), its planned fibre angle and visibility."""

    index: int  # index into the planned path, -1 if the revolution never crosses
    point: np.ndarray  # mm
    normal: np.ndarray
    tangent: np.ndarray  # planned direction of travel
    planned_deg: float
    visible: bool


def crossing(planned, k, cal, geo, processing):
    """Crossing point of revolution k. Visible if a pixel inside the crop polygon
    sees it and its incidence is within the limit."""
    axis = cal.axis_dir / np.linalg.norm(cal.axis_dir)
    centre = -cal.R.T @ cal.t
    towards_camera = centre - cal.axis_point
    towards_camera -= (towards_camera @ axis) * axis
    plane_normal = np.cross(axis, towards_camera)
    plane_normal /= np.linalg.norm(plane_normal)

    rel = planned.point - cal.axis_point
    facing = np.einsum("ij,ij->i", planned.point - centre, planned.normal) < 0
    candidate = (planned.revolution == k) & facing & (rel @ towards_camera > 0)
    off_plane = np.where(candidate, np.abs(rel @ plane_normal), np.inf)
    i = int(np.argmin(off_plane))
    if not off_plane[i] <= MAX_OFF_PLANE_MM:
        nan = np.full(3, np.nan)
        return Crossing(-1, nan, nan, nan, np.nan, False)

    p, n = planned.point[i], planned.normal[i]
    t = planned.point[min(i + 1, len(rel) - 1)] - planned.point[max(i - 1, 0)]
    t /= np.linalg.norm(t)
    e_a, e_r = fibre_frame(n, cal.axis_dir)
    planned_deg = float(wrap_angle(np.degrees(np.arctan2(t @ e_r, t @ e_a))))

    with np.errstate(invalid="ignore"):
        seen = np.nanmin(np.linalg.norm(geo.point - p, axis=-1)) < SAME_POINT_MM
    steep = cos_incidence(p, n, cal.R, cal.t) < np.cos(
        np.radians(processing.incidence_limit_deg)
    )
    return Crossing(i, p, n, t, planned_deg, bool(seen and not steep))


def smooth_fibre(fibre, size=SMOOTH_PX):
    """Fibre angle averaged over a size x size window of valid pixels (axial
    angles, averaged as doubled-angle vectors); NaN where the input is NaN."""
    valid = np.isfinite(fibre)
    doubled = np.radians(2.0 * np.where(valid, fibre, 0.0))
    c = ndimage.uniform_filter(np.where(valid, np.cos(doubled), 0.0), size)
    s = ndimage.uniform_filter(np.where(valid, np.sin(doubled), 0.0), size)
    return np.where(valid, 0.5 * np.degrees(np.arctan2(s, c)), np.nan)


def measured_tow(fibre_before, fibre_after, geo):
    """Measured tow in the flattened image: cells valid after that were invalid
    before or whose fibre angle changed by more than MIN_CHANGE_DEG, in connected
    regions of at least MIN_AREA_MM2. The angles are smoothed for this test only
    (single-pixel noise exceeds the threshold on real tows); validity and all
    later steps use the unsmoothed fibre angle."""
    valid_before, valid_after = np.isfinite(fibre_before), np.isfinite(fibre_after)
    with np.errstate(invalid="ignore"):
        change = wrap_angle(smooth_fibre(fibre_after) - smooth_fibre(fibre_before))
        turned = np.abs(change) > MIN_CHANGE_DEG
    changed = valid_after & (~valid_before | turned)
    flat = flatten(changed.astype(np.float32), geo) == 1
    labels, _ = ndimage.label(flat)
    area = np.bincount(labels.ravel()) * geo.flat_spacing**2
    keep = area >= MIN_AREA_MM2
    keep[0] = False  # background
    return keep[labels]


def match_revolution(tow_cells, cross, cal, geo):
    """Delta position (mm, along n x t) and Delta angle (deg) of the measured tow
    at the crossing point, from a centre line fitted in the flattened image.

    Coordinates are relative to the crossing point; the circumferential one is
    rescaled from r_ref to the radius at the crossing point. Returns
    (delta_position_mm, delta_angle_deg, cells used).
    """
    axis = cal.axis_dir / np.linalg.norm(cal.axis_dir)
    axial_c, arc_c = flat_coordinates(
        cross.point[None], cal.axis_point, axis, geo.r_ref, geo.phi_centre_deg
    )
    rel = cross.point - cal.axis_point
    scale = np.linalg.norm(rel - (rel @ axis) * axis) / geo.r_ref
    rows, cols = np.nonzero(tow_cells)
    xy = np.column_stack(
        [
            geo.flat_origin[0] + geo.flat_spacing * cols - axial_c[0],
            (geo.flat_origin[1] + geo.flat_spacing * rows - arc_c[0]) * scale,
        ]
    )
    # Planned direction of travel and side n x t in (axial, arc) coordinates.
    e_a, e_r = fibre_frame(cross.normal, cal.axis_dir)
    d = np.array([cross.tangent @ e_a, cross.tangent @ e_r])
    d /= np.linalg.norm(d)
    near = (np.abs(xy @ d) <= WINDOW_ALONG_MM) & (
        np.abs(xy @ np.array([d[1], -d[0]])) <= WINDOW_ACROSS_MM
    )
    if near.sum() < MIN_CELLS:
        return np.nan, np.nan, int(near.sum())
    pts = xy[near]
    centre = pts.mean(axis=0)
    u = np.linalg.svd(pts - centre, full_matrices=False)[2][0]
    u = u if u @ d > 0 else -u
    delta_angle = wrap_angle(np.degrees(np.arctan2(u[1], u[0])) - cross.planned_deg)
    delta_position = centre @ np.array([u[1], -u[0]])  # side of the measured line
    return float(delta_position), float(delta_angle), int(near.sum())


def tow_table(run, cal, geo, planned, fibre_maps):
    """One row per planned revolution: crossing point, planned angle, the frame
    it was measured in and the measured Delta position / Delta angle (NaN if not
    visible or no tow found). fibre_maps: fibre angle per pixel for each frame
    name of the run.

    Frames are numbered rev000, rev001, ... (a gap in an older run is a missed
    frame) and the measured tow of a frame is the change from the previous frame
    in the log. Revolution k is expected in frame k - shift. If that frame exists
    and the revolution is visible, it and its neighbours (expected, +1, -1, each
    after the last matched frame) are tried; the first whose measured tow lies
    at the crossing point (Delta angle within MAX_MATCH_DEG) is used and sets the
    shift, so a slip between the touch-down model and the frames (e.g. an extra
    mandrel turn at a turnaround) moves the assignment instead of losing the
    tows. A missing frame stays a gap. Rows run until the expected frame lies
    beyond the last frame."""
    names = [f.name for f in run.frames]
    position = {int(n.removeprefix("rev")): i for i, n in enumerate(names) if i > 0}
    tows = {}

    def measure(i, cross):
        if i not in tows:
            tows[i] = measured_tow(fibre_maps[names[i - 1]], fibre_maps[names[i]], geo)
        return match_revolution(tows[i], cross, cal, geo)

    rows = []
    shift, last, k = 0, 0, 0
    while position and k - shift <= max(position):
        cross = crossing(planned, k, cal, geo, run.processing)
        expected = k - shift
        frame = position.get(expected)
        delta_position = delta_angle = np.nan
        cells = 0
        if cross.visible and frame is not None:  # a missing frame stays a gap
            for n in (expected, expected + 1, expected - 1):
                i = position.get(n)
                if i is None or i <= last:
                    continue
                dp, da, used = measure(i, cross)
                if abs(da) <= MAX_MATCH_DEG:  # NaN (no tow) never matches
                    delta_position, delta_angle, cells = dp, da, used
                    frame, shift, last = i, k - n, i
                    break
        rows.append(
            {
                "revolution": k,
                "frame": names[frame] if frame is not None else "",
                "visible": cross.visible,
                "x_mm": float(cross.point[0]),
                "y_mm": float(cross.point[1]),
                "z_mm": float(cross.point[2]),
                "planned_angle_deg": cross.planned_deg,
                "delta_position_mm": delta_position,
                "delta_angle_deg": delta_angle,
                "tow_cells": cells,
            }
        )
        k += 1
    return rows


# Package only (not in the notebook) -----------------------------------------------


def plan_label(values, in_revolution):
    """Most frequent ply or circuit of a revolution's planned points (the lowest
    on a tie); -1 from a tow file (no labels) or for a revolution without points."""
    if values is None or not in_revolution.any():
        return -1
    labels, counts = np.unique(values[in_revolution], return_counts=True)
    return int(labels[counts.argmax()])


def add_plan_labels(rows, planned):
    """Adds the ply and circuit of the plan (`plan_label`) to each `tow_table` row."""
    for row in rows:
        in_revolution = planned.revolution == row["revolution"]
        row["ply"] = plan_label(planned.ply, in_revolution)
        row["circuit"] = plan_label(planned.circuit, in_revolution)
    return rows
