import numpy as np
import pandas as pd
import pytest
from bank_simulator import simulate

from bank_forecaster.scenarios import fit_banks, run_scenario

RNG = np.random.default_rng(1)
MODEL = {
    "level": [9.0, 8.5],
    "growth": [0.02, 0.01],
    "carry_over": [-0.4, -0.6],
    "last_surprise": [0.10, -0.05],
    "normal": RNG.normal(0, 0.05, (60, 2)).tolist(),
    "stress": RNG.normal(0, 0.20, (30, 2)).tolist(),
}
CALM = {"revenue_shock": 0.0, "expense_shock": 0.0, "stress_probability": 0.0}


def run(paths=1000, **changes):
    settings = {"stress_probability": 0.0, "shock": [0.0, 0.0], "quarters": 4, "seed": 0}
    return simulate(**{**MODEL, **settings, **changes}, paths=paths)


def simulate_in_python(stress_probability, shock, quarters, paths, seed, **model):
    """The same model as rust/src/lib.rs, one NumPy step per quarter."""
    rng = np.random.default_rng(seed)
    normal, stress = np.array(model["normal"]), np.array(model["stress"])
    level = np.tile(model["level"], (paths, 1)) + shock
    previous = np.array(model["last_surprise"])
    total = np.zeros((paths, 2))
    for _ in range(quarters):
        stressed = rng.random((paths, 1)) < stress_probability
        surprise = np.where(stressed, rng.choice(stress, paths), rng.choice(normal, paths))
        level = level + model["growth"] + surprise + np.array(model["carry_over"]) * previous
        previous = surprise
        total += np.exp(level)
    return total


def test_without_surprises_the_path_matches_the_formula_by_hand():
    nothing = [[0.0, 0.0]]
    total = run(paths=1, normal=nothing, stress=nothing, quarters=2)[0]
    first = 9.0 + 0.02 - 0.4 * 0.10  # last quarter's surprise carries over once
    assert total[0] == pytest.approx(np.exp(first) + np.exp(first + 0.02))


def test_rust_and_python_give_the_same_distribution():
    settings = {"stress_probability": 0.3, "shock": [-0.1, 0.05], "quarters": 4}
    rust = run(paths=200_000, **settings)
    python = simulate_in_python(**MODEL, **settings, paths=200_000, seed=0)
    points = [5, 25, 50, 75, 95]
    np.testing.assert_allclose(
        np.percentile(rust, points, axis=0), np.percentile(python, points, axis=0), rtol=0.01
    )
    correlation = [np.corrcoef(totals.T)[0, 1] for totals in (rust, python)]
    assert correlation[0] == pytest.approx(correlation[1], abs=0.01)


def test_same_seed_repeats_and_a_new_seed_does_not():
    np.testing.assert_array_equal(run(), run())
    assert not np.array_equal(run(), run(seed=1))
    # Path 5 is the same however many paths are run.
    np.testing.assert_array_equal(run(paths=1500), run(paths=5000)[:1500])


@pytest.mark.parametrize(
    "bad", [{"normal": []}, {"stress": []}, {"stress_probability": 1.5}, {"paths": 0}]
)
def test_bad_inputs_raise_an_error(bad):
    with pytest.raises(ValueError):
        run(**bad)
    with pytest.raises(ValueError):
        run_scenario(MODEL, -1.0, 0.0, 0.0)


def test_shocks_and_stress_do_what_they_say():
    calm = run_scenario(MODEL, **CALM)
    lower = run_scenario(MODEL, **{**CALM, "revenue_shock": -0.10})
    assert lower["revenue_median"] == pytest.approx(0.9 * calm["revenue_median"])
    assert lower["expense_median"] == calm["expense_median"]
    stressed = run_scenario(MODEL, **{**CALM, "stress_probability": 1.0})
    assert stressed["net_p10"] < calm["net_p10"]
    assert stressed["net_p90"] > calm["net_p90"]


def test_merger_quarters_are_left_out_and_surprises_are_centred():
    quarters = pd.period_range("2007Q1", "2012Q4", freq="Q")
    growth = RNG.normal(0.01, 0.02, (len(quarters), 2))
    growth[6] = 1.0  # 2008 Q3: a merger more than doubles the bank
    history = pd.DataFrame(np.exp(8 + growth.cumsum(axis=0)), columns=["revenue", "expense"])
    history = history.assign(bank="A", quarter=quarters, merged_banks=None)
    history.loc[6, "merged_banks"] = "Another Bank"
    model = fit_banks(history)["A"]
    assert len(model["normal"]) == len(quarters) - 3  # first, merger and following quarter
    assert len(model["stress"]) == 8 - 2
    assert np.abs(model["normal"]).max() < 0.5
    assert model["normal"].mean(axis=0) == pytest.approx([0, 0])
