import math

import pytest
import game.kite as mod

CASES = [
    ("kte_wind_clock", (1,)),
    ("kte_tension_substep", (1,)),
    ("kte_attack_integrate", (1,)),
    ("kte_reel_queue", (1,)),
    ("kte_line_generation", (1,)),
    ("kte_replay_axis", (1,)),
    ("load_kite", (1,)),
    ("build_kite", (1,)),
    ("step_kite", (1,)),
    ("validate_kite", (1,)),
    ("metrics_kite", (1,)),
    ("audit_kite", (1,)),
    ("fallback_kite", (1,)),
    ("determinism_kite", (1,)),
    ("replay_kite", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None


# --- 1. wind merged on a monotonic clock -----------------------------------


def test_wind_same_instant_pushes_are_superposed_not_overwritten():
    result = mod.kte_wind_clock(
        {"samples": [{"t": 0.016, "gust": 4.0, "seq": 1}, {"t": 0.016, "gust": 9.0, "seq": 2}]}
    )
    # A last-writer-wins merge would report 4.0 (the later-arriving push);
    # superposition conserves the peak gust of the frame.
    assert result["gust"] == pytest.approx(9.0)
    assert result["peak_gust"] == pytest.approx(9.0)
    assert result["overwritten"] is True
    assert result["collision_count"] == 1
    assert result["stable"] is True


def test_wind_rejects_pushes_behind_committed_clock():
    result = mod.kte_wind_clock(
        {"samples": [{"t": 0.5, "gust": 3.0, "seq": 0}, {"t": 0.2, "gust": 8.0, "seq": 1}], "committed": 0.5}
    )
    assert result["gust"] == pytest.approx(3.0)
    assert result["dropped_count"] == 1
    assert result["dropped"][0]["reason"] == "behind_committed_clock"


def test_wind_orders_by_timestamp_then_arrival():
    result = mod.kte_wind_clock(
        [[0.02, 2.0, 1], [0.01, 7.0, 0]], committed=0.0
    )
    assert [s["t"] for s in result["applied"]] == [0.01, 0.02]
    assert result["gust"] == pytest.approx(2.0)


# --- 2. tension on physics substeps ----------------------------------------


def test_tension_is_solved_on_multiple_substeps():
    result = mod.kte_tension_substep(
        {"line": {"rest_length": 30.0, "length": 30.0, "reel_rate": 0.2}, "gust": 6.0, "dt": 1.0 / 60.0}
    )
    assert result["solved"] == "physics_substep"
    assert result["substeps"] > 1
    assert len(result["tension_trace"]) == result["substeps"]
    assert result["stable"] is True
    # A smooth ramp has no roughness, so a substep solve is not a step.
    assert result["jitter"] < 1e-6


def test_tension_substep_size_respects_bound():
    result = mod.kte_tension_substep({"line": {"length": 30.2}, "dt": 0.1, "h_max": 1.0 / 240.0})
    assert result["h"] <= 1.0 / 240.0 + 1e-12
    assert result["substeps"] == math.ceil(0.1 / (1.0 / 240.0))


# --- 3. continuous angle-of-attack integration -----------------------------


def test_attack_detects_stall_inside_frame():
    result = mod.kte_attack_integrate({"attitude": {"alpha": 0.10, "roll_rate": 60.0}, "dt": 1.0 / 60.0})
    assert result["stalled"] is True
    assert result["lift_model"] == "separated"
    assert result["stall_time"] is not None
    assert 0.0 <= result["stall_time"] <= 1.0 / 60.0


def test_attack_negative_roll_crosses_stall_symmetrically():
    result = mod.kte_attack_integrate({"attitude": {"alpha": -0.10, "roll_rate": -60.0}, "dt": 1.0 / 60.0})
    assert result["alpha"] < -result["alpha_stall"]
    assert result["stall_time"] is not None


def test_attack_below_stall_stays_attached():
    result = mod.kte_attack_integrate({"attitude": {"alpha": 0.05, "roll_rate": 1.0}, "dt": 1.0 / 60.0})
    assert result["stalled"] is False
    assert result["lift_model"] == "attached"
    assert result["stall_time"] is None


# --- 4. reel/brake committed on one queue ----------------------------------


def test_reel_is_paired_with_brake_on_same_tick():
    result = mod.kte_reel_queue(
        {"commands": [{"kind": "reel", "value": 0.5, "tick": 1, "seq": 1},
                      {"kind": "brake", "value": 0.1, "tick": 1, "seq": 2}]}
    )
    assert result["applied_count"] == 2
    assert result["line_rate"] == pytest.approx(0.4)
    assert result["reversals"] == 0
    kinds = [(c["kind"], c["applied_tick"]) for c in result["applied"]]
    assert kinds == [("reel", 1), ("brake", 1)]


def test_reel_without_brake_is_deferred_not_applied():
    result = mod.kte_reel_queue({"commands": [{"kind": "reel", "value": 0.5, "tick": 1, "seq": 1}]})
    assert result["applied_count"] == 0
    assert result["deferred_count"] == 1
    assert result["deferred"][0]["reason"] == "brake_not_submitted"
    assert result["line_rate"] == 0.0


def test_reel_queue_uses_authoritative_order_not_arrival():
    result = mod.kte_reel_queue(
        [[ "brake", 0.1, 2, 5 ], [ "reel", 0.5, 1, 9 ]]
    )
    # brake was submitted first in arrival order but belongs to a later tick
    assert [c["kind"] for c in result["applied"]] == ["reel", "brake"]
    assert result["line_rate"] == pytest.approx(0.4)


# --- 5. elasticity rebuilt per equipment generation ------------------------


def test_wear_without_generation_bump_rebuilds_elasticity():
    first = mod.kte_line_generation({"equipment": {"generation": 1, "wear": 0.0}})
    worn = mod.kte_line_generation({"equipment": {"generation": 1, "wear": 0.3}, "previous": first["cache"]})
    assert worn["rebuilt"] is True
    assert worn["stale_generation"] is True
    assert worn["k"] < first["k"]
    assert worn["elastic_shift"] < 0.0


def test_generation_bump_rebuilds_even_without_wear():
    first = mod.kte_line_generation({"equipment": {"generation": 1, "wear": 0.1}})
    second = mod.kte_line_generation({"equipment": {"generation": 2, "wear": 0.1}, "previous": first["cache"]})
    assert second["rebuilt"] is True
    assert second["stale_generation"] is False


def test_identical_equipment_reuses_cache():
    first = mod.kte_line_generation({"equipment": {"generation": 3, "wear": 0.2}})
    second = mod.kte_line_generation({"equipment": {"generation": 3, "wear": 0.2}, "previous": first["cache"]})
    assert second["rebuilt"] is False
    assert second["k"] == pytest.approx(first["k"])


# --- 6. replay on the authoritative axis -----------------------------------


def test_replay_orders_by_authoritative_not_wall_clock():
    result = mod.kte_replay_axis(
        {"events": [
            {"player": "A", "local_t": 10.05, "authoritative_t": 10.00, "kind": "gust", "seq": 1},
            {"player": "B", "local_t": 10.00, "authoritative_t": 10.02, "kind": "gust", "seq": 2},
        ]}
    )
    assert result["authoritative_order"] == ["A:1", "B:2"]
    assert result["local_order"] == ["B:2", "A:1"]
    assert result["inversion_count"] == 1
    assert result["consistent"] is False


def test_replay_ranking_uses_finish_times():
    result = mod.kte_replay_axis(
        {"events": [
            {"player": "A", "local_t": 5.0, "authoritative_t": 3.0, "kind": "finish", "seq": 1},
            {"player": "B", "local_t": 4.0, "authoritative_t": 2.0, "kind": "finish", "seq": 2},
        ]}
    )
    assert [r["player"] for r in result["ranking"]] == ["B", "A"]
    assert result["ranking"][0]["position"] == 1


# --- integration / determinism / validation --------------------------------


def _demo_state():
    return {
        "wind": {"samples": [{"t": 0.01, "gust": 5.0, "seq": 1}]},
        "line": {"wear": 0.2, "length": 30.2},
        "reel": {"queue": [{"kind": "reel", "value": 0.1, "tick": 1, "seq": 1},
                           {"kind": "brake", "value": 0.02, "tick": 1, "seq": 2}]},
        "attitude": {"roll_rate": 40.0},
    }


def test_step_kite_applies_all_six_stages():
    stepped = mod.step_kite(_demo_state())
    last = stepped["last"]
    assert last["gust"] == pytest.approx(5.0)
    assert last["substeps"] > 1
    assert last["reel_reversals"] == 0
    assert last["generation_rebuilt"] is True
    assert last["stalled"] is True and last["stall_time"] is not None
    assert mod.validate_kite(stepped)["ok"] is True
    assert mod.audit_kite(stepped)["passed"] == mod.audit_kite(stepped)["total"]


def test_determinism_repeats_exactly():
    result = mod.determinism_kite(_demo_state(), runs=3)
    assert result["deterministic"] is True
    assert len(set(result["digests"])) == 1


def test_replay_kite_consumes_events_in_axis_order():
    result = mod.replay_kite(
        {"events": [
            {"player": "A", "local_t": 0.2, "authoritative_t": 0.1, "kind": "gust", "value": 4.0},
            {"player": "B", "local_t": 0.1, "authoritative_t": 0.2, "kind": "gust", "value": 6.0},
        ]}
    )
    assert result["frame_count"] == 2
    assert [f["player"] for f in result["frames"]] == ["A", "B"]
    assert result["inversion_count"] == 1


def test_fallback_recovers_invalid_state():
    broken = {"dt": 50.0, "line": {"wear": 3.0, "nominal_diameter": -1.0, "generation": 0},
              "attitude": {"alpha_stall": 9.0}}
    result = mod.fallback_kite(broken)
    assert result["recovered"] is True
    assert result["valid"] is True
    fixed = result["state"]
    assert 0.0 <= fixed["line"]["wear"] < 1.0
    assert fixed["line"]["generation"] >= 1
    assert 0.0 < fixed["attitude"]["alpha_stall"] < math.pi / 2.0
    assert fixed["dt"] <= 0.1


def test_metrics_summarises_history():
    state = mod.step_kite(_demo_state())
    metrics = mod.metrics_kite(state)
    assert metrics["samples"] == 1
    assert metrics["stall_events"] == 1
    assert metrics["reel_reversals"] == 0
    assert metrics["max_tension"] >= metrics["last_tension"] - 1e-9
