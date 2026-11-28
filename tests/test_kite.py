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
