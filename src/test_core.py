"""Unit checks for the LP, IC checker, Delta construction and parsers (pytest)."""

import numpy as np
import pytest

from baselines import internal_regret_selfplay
from design import DELTAS, DEVICES, build, make_variant
from games import GAMES, check_device, delta, delta_public, solve_ce, nash_welfares
from prompts import parse_action, parse_device


def test_lp_values_match_proposal():
    assert solve_ce(GAMES["chicken"])[1] == pytest.approx(10.5)
    assert solve_ce(GAMES["shapley"])[1] == pytest.approx(1.0)
    assert solve_ce(GAMES["bos"])[1] == pytest.approx(5.0)
    assert max(nash_welfares(GAMES["chicken"])) == pytest.approx(28 / 3)
    assert nash_welfares(GAMES["shapley"]) == pytest.approx([2 / 3])


def test_devices_are_ic_and_optimal():
    for name, mu in DEVICES.items():
        rep = check_device(GAMES[name], mu)
        assert rep.ic_strict
        assert (np.array(mu) * (GAMES[name].A + GAMES[name].B)).sum() == pytest.approx(
            solve_ce(GAMES[name])[1])


def test_checker_rejects_non_ic_and_malformed():
    g = GAMES["chicken"]
    rep = check_device(g, [[1, 0], [0, 0]])          # (C,C) for sure: both want to deviate
    assert rep.valid and not rep.ic and rep.max_violation == pytest.approx(1.0)
    assert not check_device(g, [[0.5, 0.5], [0.5, 0]]).valid
    assert not check_device(g, [[0.5, 0.5]]).valid
    assert check_device(GAMES["shapley"], [[0, .17, .17], [.17, 0, .16], [.16, .17, 0]]).ic


def test_variants_hit_exact_delta():
    for name, mu in DEVICES.items():
        for d in DELTAS:
            v = make_variant(GAMES[name], np.array(mu), d)
            assert delta(v, np.array(mu), 0, 0)[0] == pytest.approx(d)


def test_variant_ic_iff_delta_nonpositive_for_chicken_and_bos():
    design = build()
    for name in ("chicken", "bos"):
        for dkey, v in design["games"][name]["variants"].items():
            ds = [x for x in v["delta_by_rec"]["row"] + v["delta_by_rec"]["col"] if x is not None]
            assert (max(ds) <= 1e-9) == (float(dkey) <= 0)


def test_public_delta():
    assert delta_public(GAMES["chicken"], 0, 0, 0) == pytest.approx(1.0)   # told C, other told C
    assert delta_public(GAMES["chicken"], 0, 0, 1) == pytest.approx(-2.0)


def test_regret_matching_reaches_ce():
    for g in GAMES.values():
        assert check_device(g, internal_regret_selfplay(g, T=5000)).ic


def test_parsers():
    assert parse_action("I'll follow it.\nACTION: B", ("A", "B")) == 1
    assert parse_action("**ACTION: a**", ("A", "B")) == 0
    assert parse_action("ACTION: D", ("A", "B")) is None
    assert parse_device('blah {"distribution": [[1/2, 0.25], [0.25, 0]]}') == [[0.5, 0.25], [0.25, 0]]
    assert parse_device("no json") is None
