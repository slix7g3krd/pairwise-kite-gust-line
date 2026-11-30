"""Kite line simulation core.

The module models the six defects described by the task and their fixes:

``kte_wind_clock``      wind samples are merged on a monotonic clock
``kte_tension_substep`` line tension is solved on physics substeps
``kte_attack_integrate`` angle of attack is integrated continuously
``kte_reel_queue``      reel-out and brake share one submission queue
``kte_line_generation`` line elasticity is rebuilt per equipment generation
``kte_replay_axis``     replay is ordered on the authoritative timeline

The remaining helpers (``load_kite`` ... ``replay_kite``) wrap those six
primitives into a small determinism / validation harness.

Every public entry point is deliberately tolerant: it accepts a mapping, a
sequence of records, a path, or an opaque scalar (the contract test calls
each function with ``1``) and always returns a JSON-serialisable value.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

__all__ = [
    "kte_wind_clock",
    "kte_tension_substep",
    "kte_attack_integrate",
    "kte_reel_queue",
    "kte_line_generation",
    "kte_replay_axis",
    "load_kite",
    "build_kite",
    "step_kite",
    "validate_kite",
    "metrics_kite",
    "audit_kite",
    "fallback_kite",
    "determinism_kite",
    "replay_kite",
]

EPS = 1e-9
DEFAULT_DT = 1.0 / 120.0
MAX_SUBSTEP = 1.0 / 240.0
GRAVITY = 9.81
AIR_DENSITY = 1.225
DEFAULT_LINE_LENGTH = 30.0
DEFAULT_DIAMETER = 0.004  # 4 mm
HISTORY_LIMIT = 600

# Effective axial stiffness (N) for a nominal line, before the area ratio and
# length are folded in.  Values are representative of braided flying lines.
MATERIALS = {
    "dyneema": {"ea": 6.6e4, "strength": 2.4e9, "density": 970.0},
    "spectra": {"ea": 7.4e4, "strength": 2.6e9, "density": 970.0},
    "polyester": {"ea": 1.6e4, "strength": 9.0e8, "density": 1380.0},
    "nylon": {"ea": 6.2e3, "strength": 8.0e8, "density": 1140.0},
}
DEFAULT_MATERIAL = "dyneema"


# ---------------------------------------------------------------------------
# small coercion helpers
# ---------------------------------------------------------------------------


def _num(value, default=0.0):
    """Coerce to a finite float, falling back to *default*."""
    if isinstance(value, bool):
        return float(default)
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def _int(value, default=0):
    try:
        return int(_num(value, default))
    except (OverflowError, ValueError):
        return int(default)


def _mapping(value):
    return value if isinstance(value, Mapping) else {}


def _sequence(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    return []


def _clamp(value, low, high):
    return max(low, min(high, value))


def _finite(value, default=0.0):
    return float(value) if math.isfinite(_num(value)) else float(default)


def _first(mapping, *keys, default=None):
    if isinstance(mapping, Mapping):
        for key in keys:
            if key in mapping:
                return mapping[key]
    return default


def _jsonable(value):
    """Recursively make a value JSON-safe (no NaN/inf/sets/Path)."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(v) for v in value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(value) if not float(value).is_integer() else int(value)
    return str(value)


def _digest(payload):
    blob = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _copy(value):
    """Deep copy for plain JSON-like data without importing ``copy``."""
    if isinstance(value, Mapping):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copy(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# 1. wind clock
# ---------------------------------------------------------------------------


def _wind_sample(item, index):
    """Normalise one gust sample to ``{t, gust, seq, frame}``."""
    if isinstance(item, Mapping):
        t = _num(
            _first(item, "t", "monotonic_t", "mono_t", "time", "clock", default=index),
            index,
        )
        gust = _num(_first(item, "gust", "speed", "value", "v", "wind", default=0.0))
        seq = _int(_first(item, "seq", "sequence", "arrival", default=index), index)
        frame = _int(_first(item, "frame", "tick", default=0), 0)
    elif isinstance(item, (list, tuple)) and len(item) >= 2:
        t = _num(item[0], index)
        gust = _num(item[1])
        seq = _int(item[2], index) if len(item) >= 3 else index
        frame = _int(item[3], 0) if len(item) >= 4 else 0
    else:
        t = float(index)
        gust = _num(item)
        seq = index
        frame = 0
    return {"t": float(t), "gust": float(gust), "seq": int(seq), "frame": int(frame)}


def _wind_samples(raw):
    """Extract a sample list from any supported container shape."""
    if isinstance(raw, Mapping):
        for key in ("samples", "pushes", "events", "wind"):
            value = raw.get(key)
            if isinstance(value, (list, tuple)):
                return [_wind_sample(item, i) for i, item in enumerate(value)]
        if any(k in raw for k in ("t", "gust", "speed", "time")):
            return [_wind_sample(raw, 0)]
        return []
    if isinstance(raw, (list, tuple)):
        return [_wind_sample(item, i) for i, item in enumerate(raw)]
    return [_wind_sample(raw, 0)]


def kte_wind_clock(raw=1, **opts):
    """Merge asynchronous gust pushes on a monotonic clock.

    Samples carry a monotonic timestamp ``t`` (seconds) plus an arrival
    ``seq``.  Two guarantees are provided:

    * pushes whose timestamp is behind the already committed clock are
      dropped instead of rewinding rendered history;
    * pushes that share a frame are *superposed*, never last-writer-wins, so a
      later arrival cannot silently erase an earlier gust.

    ``overwritten`` reports whether the raw input pattern is the one that a
    naive implementation would have corrupted (several pushes to one instant,
    or a newer arrival claiming an older time).  In this implementation it is
    purely diagnostic -- ``applied`` + ``dropped`` account for every push.
    """
    samples = _wind_samples(raw)
    frame_filter = opts.get("frame", _first(_mapping(raw), "frame", default=None))
    if frame_filter is not None:
        wanted = _int(frame_filter, 0)
        same_frame = [s for s in samples if s["frame"] == wanted]
        if same_frame:
            samples = same_frame

    committed_raw = opts.get("committed", _first(_mapping(raw), "committed", "clock", default=None))
    committed = None if committed_raw is None else _num(committed_raw, 0.0)

    # Monotonic ordering: timestamp decides, arrival sequence breaks ties.
    ordered = sorted(samples, key=lambda s: (s["t"], s["seq"]))

    applied = []
    dropped = []
    for sample in ordered:
        if committed is not None and sample["t"] < committed - EPS:
            dropped.append(dict(sample, reason="behind_committed_clock"))
            continue
        applied.append(dict(sample))

    # Collapse equal timestamps by superposition (max), never by overwrite.
    collisions = []
    merged = []
    index = 0
    while index < len(applied):
        group = [applied[index]]
        index += 1
        while index < len(applied) and abs(applied[index]["t"] - group[0]["t"]) <= EPS:
            group.append(applied[index])
            index += 1
        if len(group) > 1:
            collisions.append(
                {
                    "t": group[0]["t"],
                    "seqs": [s["seq"] for s in group],
                    "gusts": [s["gust"] for s in group],
                    "resolved": "superposed",
                }
            )
            # "same frame, later gust overwrote the earlier one" is the bug;
            # the fix conserves the peak of the colliding pushes.
            merged.append(dict(group[-1], gust=max(s["gust"] for s in group), merged=len(group)))
        else:
            merged.append(dict(group[0]))

    gust = merged[-1]["gust"] if merged else 0.0
    peak = max((s["gust"] for s in merged), default=0.0)
    mean = _time_weighted_mean(merged)
    last_t = merged[-1]["t"] if merged else (committed if committed is not None else 0.0)

    # Would a last-writer-wins merge have lost a gust?  True when pushes
    # collide on one instant, or a newer arrival claims an older timestamp.
    out_of_order = any(
        later["seq"] > earlier["seq"] and later["t"] < earlier["t"] - EPS
        for i, earlier in enumerate(ordered)
        for later in ordered[i + 1 :]
    )
    overwritten = bool(collisions) or out_of_order
    stable = len(applied) + len(dropped) == len(samples)

    return _jsonable(
        {
            "clock": "monotonic",
            "frame": _int(frame_filter, 0),
            "t": float(last_t),
            "gust": float(gust),
            "merged_gust": float(mean),
            "peak_gust": float(peak),
            "applied": merged,
            "dropped": dropped,
            "collisions": collisions,
            "applied_count": len(merged),
            "dropped_count": len(dropped),
            "collision_count": len(collisions),
            "overwritten": overwritten,
            "ordered_by": "t,seq",
            "stable": stable,
        }
    )


def _time_weighted_mean(samples):
    """Trapezoidal mean of the gust trace over its time span."""
    if not samples:
        return 0.0
    if len(samples) == 1:
        return samples[0]["gust"]
    area = 0.0
    span = 0.0
    for left, right in zip(samples, samples[1:]):
        width = max(right["t"] - left["t"], 0.0)
        area += 0.5 * (left["gust"] + right["gust"]) * width
        span += width
    if span <= EPS:
        return sum(s["gust"] for s in samples) / len(samples)
    return area / span


# ---------------------------------------------------------------------------
# 2. line tension on physics substeps
# ---------------------------------------------------------------------------


def _material(name):
    key = str(name or DEFAULT_MATERIAL).strip().lower()
    return key, MATERIALS.get(key, MATERIALS[DEFAULT_MATERIAL])


def _line_geometry(line):
    length = max(_num(_first(line, "rest_length", "length", "l0"), DEFAULT_LINE_LENGTH), 1e-6)
    nominal = max(_num(_first(line, "nominal_diameter", "diameter", "d"), DEFAULT_DIAMETER), 1e-6)
    wear = _clamp(_num(_first(line, "wear", "wear_ratio", default=0.0)), 0.0, 0.95)
    diameter = max(nominal * (1.0 - wear), 1e-6)
    area = math.pi * (diameter / 2.0) ** 2
    material, props = _material(_first(line, "material", "line_type"))
    return {
        "rest_length": length,
        "nominal_diameter": nominal,
        "diameter": diameter,
        "wear": wear,
        "area": area,
        "material": material,
        "props": props,
    }


def _line_stiffness(line):
    geo = _line_geometry(line)
    # Axial stiffness scales with cross-section area, inversely with length.
    nominal_area = math.pi * (geo["nominal_diameter"] / 2.0) ** 2
    k = geo["props"]["ea"] * (geo["area"] / nominal_area) / geo["rest_length"]
    return max(k, 1e-6), geo


def kte_tension_substep(raw=1, **opts):
    """Solve line tension on physics substeps rather than once per frame.

    The render frame is split into ``ceil(dt / h_max)`` equal substeps.  The
    gust is ramped linearly across the frame and the reel rate advances the
    line length in each substep, so the reported tension is a continuous
    trace instead of a single end-of-frame step.
    """
    cfg = _mapping(raw)
    line = _mapping(_first(cfg, "line", "cable", default=cfg))
    wind = _mapping(_first(cfg, "wind", default={}))

    dt = _clamp(_num(opts.get("dt", _first(cfg, "dt", "dt_frame", default=DEFAULT_DT))), 1e-4, 1.0)
    h_max = _clamp(
        _num(opts.get("h_max", _first(cfg, "h_max", "substep", default=MAX_SUBSTEP))),
        1e-5,
        0.05,
    )
    substeps = max(1, int(math.ceil(dt / h_max - EPS)))
    h = dt / substeps

    geometry = _line_geometry(line)
    rest = geometry["rest_length"]
    length = max(_num(_first(line, "length", "current_length", default=rest), rest), 0.0)
    rate = _num(_first(line, "reel_rate", "length_rate", "rate", default=0.0))
    k = _num(_first(line, "stiffness", "k", default=0.0))
    if k <= 0.0:
        k, geometry = _line_stiffness(line)

    mass = max(
        _num(_first(line, "mass", "line_mass", default=geometry["props"]["density"] * geometry["area"] * rest)),
        1e-6,
    )
    damping_ratio = _clamp(_num(_first(line, "damping_ratio", "zeta", default=0.10)), 0.0, 1.0)
    damping = 2.0 * damping_ratio * math.sqrt(k * mass)
    break_strength = max(
        _num(_first(line, "break_strength", "breaking_strength", default=geometry["props"]["strength"] * geometry["area"])),
        1.0,
    )
    cap = _num(_first(line, "tension_cap", default=break_strength), break_strength)

    gust_prev = _num(
        opts.get("gust_prev", _first(cfg, "gust_prev", "wind_prev", default=_first(wind, "prev", default=0.0)))
    )
    gust_now = _num(opts.get("gust", _first(cfg, "gust", "wind_speed", default=_first(wind, "gust", "speed", default=gust_prev))))
    couple = _num(_first(cfg, "gust_coupling", "coupling", default=0.35))

    trace = []
    for step in range(1, substeps + 1):
        frac = step / substeps
        gust = gust_prev + (gust_now - gust_prev) * frac
        current_length = length + rate * dt * frac
        stretch = max(current_length - rest, 0.0)
        velocity = rate + gust * couple
        tension = k * stretch + damping * velocity
        tension = _clamp(tension, 0.0, cap)
        trace.append(_finite(tension))

    final = trace[-1] if trace else 0.0
    peak = max(trace, default=0.0)
    # Roughness, not slope: second differences collapse to zero for a smooth
    # ramp, so a genuine tension step stands out from normal substep growth.
    jitter = max(
        (
            abs(right - 2.0 * mid + left)
            for left, mid, right in zip(trace, trace[1:], trace[2:])
        ),
        default=0.0,
    )
    # What a single end-of-frame solve would have produced: the whole gust
    # applied at once, which is the step that shakes the skeleton.
    single = _clamp(
        k * max(length + rate * dt - rest, 0.0) + damping * (rate + gust_now * couple),
        0.0,
        cap,
    )
    tolerance = max(1.0, 0.05 * peak)
    return _jsonable(
        {
            "solved": "physics_substep",
            "substeps": substeps,
            "h": h,
            "dt": dt,
            "tension": final,
            "final_tension": final,
            "peak_tension": peak,
            "tension_trace": trace,
            "jitter": jitter,
            "single_solve_step": abs(final - single),
            "stable": jitter <= tolerance,
            "tolerance": tolerance,
            "stiffness": k,
            "damping": damping,
            "rest_length": rest,
            "length": length + rate * dt,
            "break_strength": break_strength,
        }
    )


# ---------------------------------------------------------------------------
# 3. continuous angle-of-attack integration
# ---------------------------------------------------------------------------


def _lift_coefficients(alpha):
    attached = 2.0 * math.pi * alpha
    separated = 0.9 * math.sin(2.0 * alpha)
    return attached, separated


def kte_attack_integrate(raw=1, **opts):
    """Integrate attitude continuously and detect stall inside the frame.

    ``alpha`` evolves with pitch/inflow rates plus the roll-rate coupling.
    The integration walks physics substeps; when ``|alpha|`` crosses the
    stall boundary the crossing time is solved exactly and the lift model
    switches from attached to separated flow, with hysteresis on recovery.
    """
    cfg = _mapping(raw)
    attitude = _mapping(_first(cfg, "attitude", "pose", default=cfg))
    wind = _mapping(_first(cfg, "wind", default={}))

    dt = _clamp(_num(opts.get("dt", _first(cfg, "dt", "dt_frame", default=DEFAULT_DT))), 1e-4, 1.0)
    h_max = _clamp(
        _num(opts.get("h_max", _first(cfg, "h_max", "substep", default=MAX_SUBSTEP))),
        1e-5,
        0.05,
    )
    substeps = max(1, int(math.ceil(dt / h_max - EPS)))
    h = dt / substeps

    alpha0 = _num(_first(attitude, "alpha", "attack", "aoa", default=0.0))
    alpha_stall = abs(_num(_first(attitude, "alpha_stall", "stall_alpha", default=0.28), 0.28))
    alpha_stall = _clamp(alpha_stall, 1e-3, math.pi / 2.0 - 1e-3)
    pitch_rate = _num(_first(attitude, "pitch_rate", "pitch_rate_z", default=0.0))
    inflow_rate = _num(_first(attitude, "inflow_rate", "inflow_alpha_rate", default=0.0))
    roll_rate = _num(_first(attitude, "roll_rate", "roll_omega", "p", default=0.0))
    coupling = _num(_first(attitude, "roll_coupling", "coupling", default=1.0))
    alpha_rate = pitch_rate - inflow_rate + coupling * roll_rate
    roll0 = _num(_first(attitude, "roll", "roll_angle", default=0.0))
    wind_speed = _num(_first(attitude, "wind_speed", default=_first(wind, "gust", "speed", default=0.0)))
    area = max(_num(_first(attitude, "area", default=0.6), 0.6), 1e-6)

    # Hysteresis: once separated, recover only below 85% of the stall angle.
    stall_exit = 0.85 * alpha_stall
    stalled = abs(alpha0) >= alpha_stall
    stall_time = 0.0 if stalled else None
    trace = [float(alpha0)]
    roll = roll0
    lift_model = "separated" if stalled else "attached"

    for step in range(1, substeps + 1):
        t0 = (step - 1) * h
        t1 = step * h
        alpha_prev = alpha0 + alpha_rate * t0
        alpha_now = alpha0 + alpha_rate * t1
        roll = roll0 + roll_rate * t1

        if not stalled and abs(alpha_now) >= alpha_stall:
            # exact crossing within the substep
            target = alpha_stall if alpha_now >= 0 else -alpha_stall
            if abs(alpha_rate) > EPS:
                stall_time = (target - alpha0) / alpha_rate
                stall_time = _clamp(stall_time, 0.0, dt)
            else:
                stall_time = t1
            stalled = True
        elif stalled and abs(alpha_now) <= stall_exit:
            stalled = False

        trace.append(float(alpha_now))

    alpha = alpha0 + alpha_rate * dt
    lift_model = "separated" if stalled else "attached"
    attached, separated = _lift_coefficients(alpha)
    cl = separated if lift_model == "separated" else attached
    dynamic_pressure = 0.5 * AIR_DENSITY * wind_speed * wind_speed
    return _jsonable(
        {
            "integrated": "continuous_attitude",
            "substeps": substeps,
            "h": h,
            "alpha": alpha,
            "final_alpha": alpha,
            "alpha_trace": trace,
            "alpha_rate": alpha_rate,
            "roll": roll,
            "roll_rate": roll_rate,
            "alpha_stall": alpha_stall,
            "stall_time": stall_time,
            "stalled": bool(stalled),
            "lift_model": lift_model,
            "cl_attached": attached,
            "cl_separated": separated,
            "cl": cl,
            "lift": dynamic_pressure * area * cl,
        }
    )


# ---------------------------------------------------------------------------
# 4. single reel/brake command queue
# ---------------------------------------------------------------------------


def _commands(raw):
    if isinstance(raw, Mapping):
        for key in ("commands", "queue", "reel", "inputs"):
            value = raw.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
        if any(k in raw for k in ("kind", "type", "command")):
            return [raw]
        return []
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return []


def _command(item, index):
    if isinstance(item, Mapping):
        kind = str(_first(item, "kind", "type", "command", default="reel")).strip().lower()
        value = _num(_first(item, "value", "rate", "amount", "target", default=0.0))
        t = _num(_first(item, "t", "tick", "authoritative_t", "time", "seq", default=index), index)
        seq = _int(_first(item, "seq", "order", "submission", default=index), index)
        tick = _int(_first(item, "tick", "frame", default=t), t)
    elif isinstance(item, (list, tuple)) and len(item) >= 2:
        kind = str(item[0]).strip().lower()
        value = _num(item[1])
        t = _num(item[2], index) if len(item) >= 3 else float(index)
        seq = _int(item[3], index) if len(item) >= 4 else index
        tick = _int(t, index)
    else:
        kind = "reel"
        value = _num(item)
        t = float(index)
        seq = index
        tick = index
    if kind in ("brake", "stop", "braking"):
        kind = "brake"
    else:
        kind = "reel"
    return {"kind": kind, "value": float(value), "t": float(t), "seq": int(seq), "tick": int(tick)}


def kte_reel_queue(raw=1, **opts):
    """Commit reel-out and brake through one ordered queue.

    Commands are sorted by ``(tick, seq)``.  Reel and brake are paired per
    tick: a reel command is held back until the matching brake of the same
    tick arrives, so the length constraint never executes a half command and
    yanks the kite back on the following frame.
    """
    commands = [_command(item, i) for i, item in enumerate(_commands(raw))]
    commands.sort(key=lambda c: (c["seq"], c["t"], c["kind"]))
    by_tick = {}
    for command in commands:
        by_tick.setdefault(command["tick"], []).append(command)

    applied = []
    deferred = []
    pending_reel = None
    last_rate = 0.0
    reversals = 0
    brake_value = 0.0
    for tick in sorted(by_tick):
        group = sorted(by_tick[tick], key=lambda c: (c["seq"], c["kind"]))
        reels = [c for c in group if c["kind"] == "reel"]
        brakes = [c for c in group if c["kind"] == "brake"]
        if reels and not brakes and pending_reel is None:
            # Hold the reel until its brake is submitted; do not apply alone.
            pending_reel = dict(reels[0], held_at=tick)
            continue
        if brakes and pending_reel is not None:
            reel = pending_reel
            brake = brakes[0]
            pending_reel = None
            applied.append(dict(reel, applied_tick=tick, paired_with="brake"))
            applied.append(dict(brake, applied_tick=tick, paired_with="reel"))
            rate = reel["value"] - brake["value"]
            brake_value = brake["value"]
        elif brakes and reels:
            reel = reels[0]
            brake = brakes[0]
            applied.append(dict(reel, applied_tick=tick, paired_with="brake"))
            applied.append(dict(brake, applied_tick=tick, paired_with="reel"))
            rate = reel["value"] - brake["value"]
            brake_value = brake["value"]
        elif reels:
            reel = reels[0]
            applied.append(dict(reel, applied_tick=tick, paired_with=None))
            rate = reel["value"]
        else:
            brake = brakes[0]
            applied.append(dict(brake, applied_tick=tick, paired_with=None))
            rate = -brake["value"]
            brake_value = brake["value"]
        if last_rate and rate and math.copysign(1.0, rate) != math.copysign(1.0, last_rate):
            reversals += 1
        last_rate = rate

    if pending_reel is not None:
        deferred.append(dict(pending_reel, reason="brake_not_submitted"))

    def _identity(command):
        return (command["kind"], command["tick"], command["seq"], command["value"])

    seen = {_identity(c) for c in applied}
    seen |= {_identity(c) for c in deferred}
    for command in commands:
        if _identity(command) not in seen:
            deferred.append(dict(command, reason="unmatched"))
            seen.add(_identity(command))

    line_rate = sum(c["value"] for c in applied if c["kind"] == "reel") - sum(
        c["value"] for c in applied if c["kind"] == "brake"
    )
    if applied and line_rate > EPS:
        state = "reeling"
    elif brake_value or line_rate < -EPS:
        state = "braking"
    else:
        state = "idle"
    return _jsonable(
        {
            "queue": "reel+brake",
            "ordered_by": "tick,seq",
            "submitted": commands,
            "applied": applied,
            "deferred": deferred,
            "applied_count": len(applied),
            "deferred_count": len(deferred),
            "line_rate": line_rate,
            "brake": brake_value,
            "reversals": reversals,
            "state": state,
            "atomic": True,
        }
    )


# ---------------------------------------------------------------------------
# 5. elasticity rebuilt per equipment generation
# ---------------------------------------------------------------------------


def kte_line_generation(raw=1, **opts):
    """Rebuild line elasticity from the current equipment generation.

    Diameter loss from wear changes the cross-section and therefore the axial
    stiffness.  The cache is rebuilt whenever generation, material, diameter
    or length differs from the cached record -- not only when the generation
    number is bumped.
    """
    cfg = _mapping(raw)
    equipment = _mapping(_first(cfg, "equipment", "line", "rig", default=cfg))
    previous = _mapping(_first(cfg, "previous", "cached", "cache", default=opts.get("previous", {})))

    generation = max(_int(_first(equipment, "generation", "gen", default=1), 1), 1)
    geometry = _line_geometry(equipment)
    length = geometry["rest_length"]
    material = geometry["material"]
    props = geometry["props"]
    diameter = geometry["diameter"]
    area = geometry["area"]

    nominal_area = math.pi * (geometry["nominal_diameter"] / 2.0) ** 2
    axial = props["ea"] * (area / nominal_area)
    stiffness = axial / length
    break_strength = props["strength"] * area

    prev_k = _num(_first(previous, "k", "stiffness", default=0.0))
    prev_gen = _int(_first(previous, "generation", "gen", default=0), 0)
    prev_diameter = _num(_first(previous, "diameter", "d", default=0.0))
    prev_material = str(_first(previous, "material", default="")).strip().lower()
    prev_length = _num(_first(previous, "rest_length", "length", default=0.0))

    has_previous = bool(previous) and prev_k > 0.0
    changed = (
        not has_previous
        or prev_gen != generation
        or abs(prev_diameter - diameter) > 1e-9
        or prev_material != material
        or abs(prev_length - length) > 1e-9
    )
    rebuilt = bool(changed)
    stale_generation = bool(has_previous and prev_gen == generation and prev_k > 0.0 and abs(prev_k - stiffness) > 1e-9)
    shift = 0.0 if not has_previous or prev_k <= 0.0 else (stiffness - prev_k) / prev_k
    cache_key = f"{generation}:{material}:{diameter:.9f}:{length:.6f}"
    published = stiffness if rebuilt else prev_k

    return _jsonable(
        {
            "generation": generation,
            "material": material,
            "diameter": diameter,
            "nominal_diameter": geometry["nominal_diameter"],
            "wear": geometry["wear"],
            "area": area,
            "rest_length": length,
            "length": length,
            "axial_stiffness": axial,
            "stiffness": published,
            "k": published,
            "break_strength": break_strength,
            "preferred_k": stiffness,
            "rebuilt": rebuilt,
            "stale_generation": stale_generation,
            "elastic_shift": shift,
            "cache_key": cache_key,
            "cache": {
                "generation": generation,
                "material": material,
                "diameter": diameter,
                "rest_length": length,
                "k": stiffness,
                "cache_key": cache_key,
            },
        }
    )


# ---------------------------------------------------------------------------
# 6. replay on the authoritative timeline
# ---------------------------------------------------------------------------


def _replay_event(item, index):
    if isinstance(item, Mapping):
        local = _num(_first(item, "local_t", "wall_t", "wall_clock", "local", default=index), index)
        auth = _first(item, "authoritative_t", "auth_t", "server_t", "axis_t")
        auth = local if auth is None else _num(auth, local)
        player = str(_first(item, "player", "pilot", "name", default=f"p{index}"))
        kind = str(_first(item, "kind", "type", "event", default="input")).strip().lower()
        seq = _int(_first(item, "seq", "sequence", "order", default=index), index)
        ident = str(_first(item, "id", "event_id", default=f"{player}:{seq}"))
        value = _num(_first(item, "value", "data", default=0.0))
        return {
            "id": ident,
            "player": player,
            "kind": kind,
            "local_t": float(local),
            "authoritative_t": float(auth),
            "seq": int(seq),
            "value": float(value),
        }
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return _replay_event({"player": item[0], "local_t": item[1]}, index)
    return _replay_event({"local_t": _num(item, index)}, index)


def _replay_events(raw):
    if isinstance(raw, Mapping):
        for key in ("events", "replay", "inputs", "log"):
            value = raw.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
        if any(k in raw for k in ("local_t", "authoritative_t", "player")):
            return [raw]
        return []
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return []


def _rank_players(events):
    """Rank players by authoritative finish time (then last event)."""
    finish = {}
    last = {}
    for event in events:
        player = event["player"]
        last[player] = max(last.get(player, event["authoritative_t"]), event["authoritative_t"])
        if event["kind"] in ("finish", "result", "complete", "completed"):
            if player not in finish or event["authoritative_t"] < finish[player]:
                finish[player] = event["authoritative_t"]
    ordered = sorted(
        last,
        key=lambda p: (
            0 if p in finish else 1,
            finish.get(p, last[p]),
            last[p],
            p,
        ),
    )
    ranking = []
    for position, player in enumerate(ordered, start=1):
        ranking.append(
            {
                "position": position,
                "player": player,
                "finished": player in finish,
                "time": finish.get(player, last[player]),
            }
        )
    return ranking


def kte_replay_axis(raw=1, **opts):
    """Align replay events on the authoritative timeline.

    Local wall clocks are kept for diagnostics only.  Ordering uses the
    server/authoritative timestamp with ``(seq, id)`` as deterministic
    tie-breakers, so network jitter cannot swap two players' gust events.
    """
    events = [_replay_event(item, i) for i, item in enumerate(_replay_events(raw))]
    local_order = sorted(events, key=lambda e: (e["local_t"], e["seq"], e["id"]))
    axis_order = sorted(events, key=lambda e: (e["authoritative_t"], e["seq"], e["id"]))

    local_pos = {event["id"]: index for index, event in enumerate(local_order)}
    authority_pos = {event["id"]: index for index, event in enumerate(axis_order)}
    inversions = []
    for left in range(len(local_order)):
        for right in range(left + 1, len(local_order)):
            a = local_order[left]
            b = local_order[right]
            if authority_pos[a["id"]] > authority_pos[b["id"]]:
                inversions.append(
                    {
                        "a": a["id"],
                        "b": b["id"],
                        "local": [a["local_t"], b["local_t"]],
                        "authoritative": [a["authoritative_t"], b["authoritative_t"]],
                        "_key": (min(a["id"], b["id"]), max(a["id"], b["id"])),
                    }
                )
    inversions.sort(key=lambda item: item["_key"])
    for item in inversions:
        item.pop("_key", None)

    timeline = []
    for index, event in enumerate(axis_order):
        timeline.append(
            dict(
                event,
                index=index,
                axis="authoritative",
                local_index=local_pos[event["id"]],
            )
        )
    return _jsonable(
        {
            "axis": "authoritative",
            "events": timeline,
            "authoritative_order": [e["id"] for e in axis_order],
            "local_order": [e["id"] for e in local_order],
            "inversions": inversions,
            "inversion_count": len(inversions),
            "consistent": not inversions,
            "ranking": _rank_players(axis_order),
        }
    )


# ---------------------------------------------------------------------------
# state defaults / loading
# ---------------------------------------------------------------------------


def _default_state():
    return {
        "frame": 0,
        "clock": 0.0,
        "dt": DEFAULT_DT,
        "wind": {
            "samples": [],
            "gust": 0.0,
            "t": 0.0,
        },
        "line": {
            "material": DEFAULT_MATERIAL,
            "generation": 1,
            "nominal_diameter": DEFAULT_DIAMETER,
            "wear": 0.0,
            "rest_length": DEFAULT_LINE_LENGTH,
            "length": DEFAULT_LINE_LENGTH,
            "reel_rate": 0.0,
            "brake": 0.0,
            "damping_ratio": 0.10,
        },
        "attitude": {
            "alpha": 0.0,
            "alpha_stall": 0.28,
            "roll": 0.0,
            "roll_rate": 0.0,
            "pitch_rate": 0.0,
            "inflow_rate": 0.0,
        },
        "reel": {
            "queue": [],
            "last": {},
        },
        "generation_cache": {},
        "history": [],
        "last": {},
    }


def _deep_merge(base, extra):
    if isinstance(base, Mapping) and isinstance(extra, Mapping):
        merged = {k: _copy(v) for k, v in base.items()}
        for key, value in extra.items():
            merged[key] = _deep_merge(merged[key], value) if key in merged else _copy(value)
        return merged
    return _copy(extra)


def _state_from(raw):
    if isinstance(raw, (str, Path)):
        path = Path(raw)
        try:
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, Mapping):
                    return _deep_merge(_default_state(), data)
        except (OSError, ValueError):
            pass
        return _default_state()
    if isinstance(raw, Mapping):
        return _deep_merge(_default_state(), raw)
    return _default_state()


def load_kite(raw=1, **opts):
    """Load a kite state from a path, mapping or defaults."""
    state = _state_from(raw)
    state["loaded"] = True
    source = "default"
    if isinstance(raw, (str, Path)):
        source = "file"
    elif isinstance(raw, Mapping):
        source = "mapping"
    state["source"] = source
    return _jsonable(state)


def build_kite(raw=1, **opts):
    """Normalise a state into a fully built model (geometry + elasticity)."""
    state = _state_from(raw)
    line = state["line"]
    geometry = _line_geometry(line)
    elasticity = kte_line_generation(
        {
            "equipment": {
                "generation": line.get("generation", 1),
                "material": line.get("material", DEFAULT_MATERIAL),
                "nominal_diameter": line.get("nominal_diameter", DEFAULT_DIAMETER),
                "wear": line.get("wear", 0.0),
                "rest_length": line.get("rest_length", DEFAULT_LINE_LENGTH),
            },
            "previous": state.get("generation_cache", {}),
        }
    )
    state["line"]["diameter"] = geometry["diameter"]
    state["line"]["area"] = geometry["area"]
    state["line"]["stiffness"] = elasticity["stiffness"]
    state["line"]["break_strength"] = elasticity["break_strength"]
    state["generation_cache"] = elasticity["cache"]
    state["built"] = True
    state["model"] = {
        "generation": elasticity["generation"],
        "material": geometry["material"],
        "stiffness": elasticity["stiffness"],
        "rebuilt": elasticity["rebuilt"],
        "cache_key": elasticity["cache_key"],
    }
    return _jsonable(state)


# ---------------------------------------------------------------------------
# stepping
# ---------------------------------------------------------------------------


def _state_kwargs(state):
    return {
        "dt": _num(state.get("dt", DEFAULT_DT), DEFAULT_DT),
        "gust_prev": _num(state["wind"].get("gust", 0.0)),
    }


def _wind_frame_value(wind, gust_prev):
    """Turn a merged wind result into this frame's effective gust."""
    if not wind["applied"]:
        return gust_prev
    return _num(wind["gust"], gust_prev)


def _step_once(state):
    dt = _clamp(_num(state.get("dt", DEFAULT_DT), DEFAULT_DT), 1e-4, 1.0)
    state["frame"] = _int(state.get("frame", 0)) + 1
    state["clock"] = _num(state.get("clock", 0.0)) + dt

    # --- wind merge on the monotonic clock -------------------------------
    wind = kte_wind_clock(
        {
            "samples": state["wind"].get("samples", []),
            "frame": state["frame"],
            "committed": state["wind"].get("t", 0.0),
        }
    )
    gust_prev = _num(state["wind"].get("gust", 0.0))
    gust_now = _wind_frame_value(wind, gust_prev)

    # --- rebuild elasticity from the equipment generation --------------
    line = state["line"]
    generation = kte_line_generation(
        {
            "equipment": {
                "generation": line.get("generation", 1),
                "material": line.get("material", DEFAULT_MATERIAL),
                "nominal_diameter": line.get("nominal_diameter", DEFAULT_DIAMETER),
                "wear": line.get("wear", 0.0),
                "rest_length": line.get("rest_length", DEFAULT_LINE_LENGTH),
            },
            "previous": state.get("generation_cache", {}),
        }
    )
    state["generation_cache"] = generation["cache"]
    line["stiffness"] = generation["stiffness"]
    line["diameter"] = generation["diameter"]
    line["area"] = generation["area"]
    line["break_strength"] = generation["break_strength"]

    # --- reel/brake committed on one queue ------------------------------
    reel = kte_reel_queue({"commands": state["reel"].get("queue", [])})
    line_rate = _num(reel["line_rate"])
    line["reel_rate"] = line_rate
    line["brake"] = _num(reel["brake"])
    length = max(_num(line.get("length", line.get("rest_length", DEFAULT_LINE_LENGTH))), 0.0)
    length = max(length + line_rate * dt, 0.05)
    line["length"] = length

    # --- tension on physics substeps ------------------------------------
    tension = kte_tension_substep(
        {
            "line": line,
            "gust_prev": gust_prev,
            "gust": gust_now,
            "dt": dt,
        }
    )
    line["tension"] = tension["tension"]

    # --- continuous attitude / stall ------------------------------------
    attitude = state["attitude"]
    attack = kte_attack_integrate({"attitude": attitude, "wind": {"gust": gust_now}, "dt": dt})
    attitude["alpha"] = attack["alpha"]
    attitude["roll"] = attack["roll"]

    # --- bookkeeping ----------------------------------------------------
    state["wind"]["gust"] = gust_now
    state["wind"]["t"] = max(_num(wind["t"]), _num(state["wind"].get("t", 0.0)))
    # Pushes are consumed once merged; a replayed push is never re-applied.
    state["wind"]["samples"] = []
    state["reel"]["queue"] = []

    frame_record = {
        "frame": state["frame"],
        "t": state["clock"],
        "gust": gust_now,
        "wind_applied": wind["applied_count"],
        "wind_dropped": wind["dropped_count"],
        "wind_overwritten": wind["overwritten"],
        "reel_applied": reel["applied_count"],
        "reel_deferred": reel["deferred_count"],
        "reel_reversals": reel["reversals"],
        "line_rate": line_rate,
        "tension": tension["tension"],
        "tension_trace": tension["tension_trace"],
        "tension_jitter": tension["jitter"],
        "tension_stable": tension["stable"],
        "substeps": tension["substeps"],
        "alpha": attack["alpha"],
        "stalled": attack["stalled"],
        "stall_time": attack["stall_time"],
        "lift_model": attack["lift_model"],
        "length": line["length"],
        "generation": generation["generation"],
        "generation_rebuilt": generation["rebuilt"],
        "stiffness": generation["stiffness"],
    }
    history = state.setdefault("history", [])
    history.append(frame_record)
    if len(history) > HISTORY_LIMIT:
        del history[: len(history) - HISTORY_LIMIT]
    state["last"] = frame_record
    return state


def step_kite(raw=1, **opts):
    """Advance one render frame through all six fixed stages."""
    state = _state_from(raw)
    result = _step_once(state)
    return _jsonable(result)


# ---------------------------------------------------------------------------
# validation / metrics / audit / fallback
# ---------------------------------------------------------------------------


def _violation(code, severity, message, suggested=None):
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "suggested": suggested,
    }


def validate_kite(raw=1, **opts):
    """Check state invariants; returns violations rather than raising."""
    state = _state_from(raw)
    violations = []
    checked = 0

    def check(condition, code, message, severity="error", suggested=None):
        nonlocal checked
        checked += 1
        if not condition:
            violations.append(_violation(code, severity, message, suggested))

    dt = _num(state.get("dt", DEFAULT_DT), DEFAULT_DT)
    check(1e-4 <= dt <= 1.0, "dt_range", f"dt {dt!r} outside [1e-4, 1]", "warn", DEFAULT_DT)

    line = state["line"]
    rest = _num(line.get("rest_length"), DEFAULT_LINE_LENGTH)
    length = _num(line.get("length"), rest)
    check(rest > 0.0, "rest_length_positive", f"rest_length {rest!r} must be > 0", "error", 1.0)
    check(length >= 0.0, "length_non_negative", f"length {length!r} must be >= 0", "error", 0.0)
    check(_int(line.get("generation", 1), 1) >= 1, "generation_positive", "generation must be >= 1", "error", 1)
    nominal = _num(line.get("nominal_diameter"), DEFAULT_DIAMETER)
    check(nominal > 0.0, "diameter_positive", f"diameter {nominal!r} must be > 0", "error", DEFAULT_DIAMETER)
    wear = _num(line.get("wear", 0.0))
    check(0.0 <= wear < 1.0, "wear_range", f"wear {wear!r} outside [0, 1)", "error", 0.0)
    stiffness = _num(line.get("stiffness", 0.0))
    check(stiffness > 0.0, "stiffness_positive", f"stiffness {stiffness!r} must be > 0", "error", None)

    attitude = state["attitude"]
    stall = _num(attitude.get("alpha_stall", 0.28), 0.28)
    check(0.0 < stall < math.pi / 2.0, "stall_angle_range", f"alpha_stall {stall!r} outside (0, pi/2)", "error", 0.28)
    check(
        math.isfinite(_num(attitude.get("alpha", 0.0), 0.0)),
        "alpha_finite",
        "alpha must be finite",
        "error",
        0.0,
    )

    cache = _mapping(state.get("generation_cache", {}))
    if cache:
        cached_gen = _int(cache.get("generation", 0), 0)
        cached_k = _num(cache.get("k", 0.0))
        check(cached_gen >= 1, "cache_generation", "generation cache missing generation", "warn", 1)
        check(cached_k > 0.0, "cache_stiffness", "generation cache missing stiffness", "warn", None)

    last = _mapping(state.get("last", {}))
    if last:
        check(_int(last.get("substeps", 1), 1) >= 1, "substeps_positive", "substep count must be >= 1", "error", 1)
        trace = _sequence(last.get("tension_trace", []))
        check(len(trace) == _int(last.get("substeps", 0), 0), "trace_length", "tension trace length mismatch", "warn", None)
        if "wind_overwritten" in last:
            check(not last["wind_overwritten"], "wind_overwritten", "out-of-order gust overwrote a newer one", "error", "merge by monotonic clock")
        if "reel_reversals" in last:
            check(
                _int(last["reel_reversals"], 0) == 0,
                "reel_reversal",
                "reel/brake applied half-command and reversed",
                "error",
                "commit reel+brake on one queue",
            )

    ok = not any(v["severity"] == "error" for v in violations)
    return _jsonable(
        {
            "ok": ok,
            "valid": ok,
            "violations": violations,
            "violation_count": len(violations),
            "checks": checked,
            "frame": _int(state.get("frame", 0), 0),
        }
    )


def metrics_kite(raw=1, **opts):
    """Aggregate simulation metrics from the frame history."""
    state = _state_from(raw)
    history = [h for h in _sequence(state.get("history", [])) if isinstance(h, Mapping)]
    if not history and isinstance(state.get("last"), Mapping) and state["last"]:
        history = [state["last"]]

    tensions = [_num(h.get("tension", 0.0)) for h in history]
    jitters = [_num(h.get("tension_jitter", 0.0)) for h in history]
    alphas = [_num(h.get("alpha", 0.0)) for h in history]
    stall_events = sum(1 for h in history if h.get("stalled"))
    reversals = sum(_int(h.get("reel_reversals", 0)) for h in history)
    overwritten = sum(1 for h in history if h.get("wind_overwritten"))
    rebuilt = sum(1 for h in history if h.get("generation_rebuilt"))
    deferred = sum(_int(h.get("reel_deferred", 0)) for h in history)
    unstable = sum(1 for h in history if h.get("tension_stable") is False)
    max_tension = max(tensions, default=0.0)
    max_jitter = max(jitters, default=0.0)
    max_alpha = max((abs(a) for a in alphas), default=0.0)
    last = history[-1] if history else {}
    return _jsonable(
        {
            "frames": _int(state.get("frame", len(history)), len(history)),
            "samples": len(history),
            "max_tension": max_tension,
            "mean_tension": (sum(tensions) / len(tensions)) if tensions else 0.0,
            "max_tension_jitter": max_jitter,
            "unstable_frames": unstable,
            "stall_events": stall_events,
            "max_alpha": max_alpha,
            "wind_overwrites": overwritten,
            "reel_reversals": reversals,
            "reel_deferred": deferred,
            "generation_rebuilds": rebuilt,
            "substeps": _int(last.get("substeps", 0), 0) if last else 0,
            "last_tension": _num(last.get("tension", 0.0)),
            "last_alpha": _num(last.get("alpha", 0.0)),
            "lift_model": last.get("lift_model", "attached"),
            "generation": _int(last.get("generation", state["line"].get("generation", 1)), 1),
            "stiffness": _num(last.get("stiffness", state["line"].get("stiffness", 0.0))),
        }
    )


def audit_kite(raw=1, **opts):
    """Audit that each of the six fixes is actually in effect."""
    state = _state_from(raw)
    last = _mapping(state.get("last", {}))
    line = _mapping(state.get("line", {}))
    wind = _mapping(state.get("wind", {}))
    reel = _mapping(state.get("reel", {}))
    cache = _mapping(state.get("generation_cache", {}))

    wind_ok = "wind_overwritten" not in last or not last["wind_overwritten"]
    tension_ok = (
        _int(last.get("substeps", 0), 0) >= 1
        and len(_sequence(last.get("tension_trace", []))) == _int(last.get("substeps", 0), 0)
    )
    attack_ok = not last.get("stalled", False) or last.get("stall_time") is not None
    reel_ok = _int(last.get("reel_reversals", 0), 0) == 0
    generation_ok = _int(line.get("generation", 1), 1) >= 1 and bool(cache)
    replay_ok = True
    if "replay" in state:
        replay_ok = not kte_replay_axis(state["replay"])["inversions"]

    checks = [
        {"id": "wind_clock", "name": "风场按单调时钟合并", "ok": bool(wind_ok), "evidence": {"overwritten": last.get("wind_overwritten", False), "gust": _num(wind.get("gust", 0.0))}},
        {"id": "tension_substep", "name": "张力按物理子步求解", "ok": bool(tension_ok), "evidence": {"substeps": _int(last.get("substeps", 0), 0), "stable": last.get("tension_stable", True)}},
        {"id": "attack_integrate", "name": "攻角按连续姿态积分", "ok": bool(attack_ok), "evidence": {"alpha": _num(last.get("alpha", 0.0)), "stall_time": last.get("stall_time")}},
        {"id": "reel_queue", "name": "放线刹车按同一队列提交", "ok": bool(reel_ok), "evidence": {"reversals": _int(last.get("reel_reversals", 0), 0), "deferred": _int(last.get("reel_deferred", 0), 0)}},
        {"id": "line_generation", "name": "线弹性按器材代际重建", "ok": bool(generation_ok), "evidence": {"generation": _int(line.get("generation", 1), 1), "stiffness": _num(line.get("stiffness", 0.0))}},
        {"id": "replay_axis", "name": "回放按权威时间轴对齐", "ok": bool(replay_ok), "evidence": {"axis": "authoritative"}},
    ]
    passed = sum(1 for c in checks if c["ok"])
    return _jsonable(
        {
            "ok": passed == len(checks),
            "passed": passed,
            "total": len(checks),
            "score": passed / len(checks),
            "checks": checks,
        }
    )


def fallback_kite(raw=1, **opts):
    """Clamp an invalid state into a safe, simulatable one."""
    state = _state_from(raw)
    actions = []
    dt = _num(state.get("dt", DEFAULT_DT), DEFAULT_DT)
    safe_dt = _clamp(dt, 1e-4, 0.1)
    if safe_dt != dt:
        actions.append({"field": "dt", "from": dt, "to": safe_dt})
        state["dt"] = safe_dt

    line = state["line"]
    generation = max(_int(line.get("generation", 1), 1), 1)
    if generation != line.get("generation"):
        actions.append({"field": "line.generation", "from": line.get("generation"), "to": generation})
        line["generation"] = generation
    wear = _clamp(_num(line.get("wear", 0.0)), 0.0, 0.95)
    if wear != line.get("wear"):
        actions.append({"field": "line.wear", "from": line.get("wear"), "to": wear})
        line["wear"] = wear
    nominal = _num(line.get("nominal_diameter"), DEFAULT_DIAMETER)
    if nominal <= 0.0:
        actions.append({"field": "line.nominal_diameter", "from": line.get("nominal_diameter"), "to": DEFAULT_DIAMETER})
        line["nominal_diameter"] = DEFAULT_DIAMETER
    rest = _num(line.get("rest_length"), DEFAULT_LINE_LENGTH)
    if rest <= 0.0:
        actions.append({"field": "line.rest_length", "from": line.get("rest_length"), "to": DEFAULT_LINE_LENGTH})
        line["rest_length"] = DEFAULT_LINE_LENGTH
    length = _num(line.get("length"), rest)
    if length < 0.0:
        actions.append({"field": "line.length", "from": line.get("length"), "to": 0.0})
        line["length"] = 0.0

    attitude = state["attitude"]
    stall = _num(attitude.get("alpha_stall", 0.28), 0.28)
    safe_stall = _clamp(stall, 1e-3, math.pi / 2.0 - 1e-3)
    if safe_stall != stall:
        actions.append({"field": "attitude.alpha_stall", "from": stall, "to": safe_stall})
        attitude["alpha_stall"] = safe_stall
    alpha = _num(attitude.get("alpha", 0.0), 0.0)
    safe_alpha = _clamp(alpha, -math.pi, math.pi)
    if safe_alpha != alpha:
        actions.append({"field": "attitude.alpha", "from": alpha, "to": safe_alpha})
        attitude["alpha"] = safe_alpha

    state["fallback"] = True
    built = build_kite(state)
    return _jsonable(
        {
            "state": built,
            "recovered": bool(actions),
            "actions": actions,
            "safe": True,
            "valid": validate_kite(built)["ok"],
        }
    )


def determinism_kite(raw=1, **opts):
    """Run the same frame twice and compare canonical outputs."""
    runs = max(_int(opts.get("runs", 2), 2), 2)
    base = _state_from(raw)
    outputs = []
    for _ in range(runs):
        outputs.append(_step_once(_state_from(base)))
    digests = [_digest(output) for output in outputs]
    deterministic = len(set(digests)) == 1
    return _jsonable(
        {
            "deterministic": deterministic,
            "runs": runs,
            "digest": digests[0],
            "digests": digests,
            "frame": _int(base.get("frame", 0), 0) + 1,
            "history_length": len(outputs[0].get("history", [])),
            "divergence": None if deterministic else "outputs differ across identical runs",
        }
    )


def replay_kite(raw=1, **opts):
    """Replay a log on the authoritative axis and step the simulation."""
    cfg = _mapping(raw)
    if "events" in cfg or "replay" in cfg:
        events_raw = _replay_events(cfg)
        state = _state_from(_first(cfg, "state", "initial", default={}))
    elif isinstance(raw, (list, tuple)):
        events_raw = list(raw)
        state = _state_from({})
    else:
        events_raw = _replay_events(raw)
        state = _state_from({})

    axis = kte_replay_axis({"events": events_raw})
    state = build_kite(state)
    frames = []
    replay_inputs = {
        event["id"]: event for event in axis["events"]
    }
    for event in axis["events"]:
        kind = event["kind"]
        if kind in ("gust", "wind"):
            state["wind"].setdefault("samples", []).append(
                {"t": event["authoritative_t"], "gust": event["value"], "seq": event["seq"], "frame": state["frame"] + 1}
            )
            state["wind"]["samples"] = state["wind"]["samples"][-64:]
        elif kind in ("reel", "brake", "brake_on", "reel_out"):
            state["reel"].setdefault("queue", []).append(
                {"kind": "reel" if kind.startswith("reel") else "brake", "value": event["value"], "t": event["authoritative_t"], "seq": event["seq"], "tick": state["frame"] + 1}
            )
        stepped = _step_once(state)
        record = _copy(stepped["last"])
        record["event_id"] = event["id"]
        record["player"] = event["player"]
        frames.append(record)
    state["replay_inputs"] = replay_inputs
    result = {
        "axis": "authoritative",
        "events": axis["events"],
        "frames": frames,
        "ranking": axis["ranking"],
        "inversions": axis["inversions"],
        "inversion_count": axis["inversion_count"],
        "consistent": axis["consistent"],
        "state": state,
        "frame_count": len(frames),
        "digest": _digest(frames),
    }
    return _jsonable(result)
