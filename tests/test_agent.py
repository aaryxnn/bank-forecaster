"""The agent is tested with the real Anthropic SDK, sending to a scripted stand-in for Claude."""

import json

import anthropic
import httpx2
import numpy as np
import pandas as pd
import pytest

from bank_forecaster.agent import check_commentary, make_tools, variance_table, write_report

QUARTERS = pd.period_range("2018Q1", "2026Q3", freq="Q")


def make_history() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    frames = []
    for bank, size in (("PNC", 8.0), ("Truist", 7.0)):
        logs = size + rng.normal(0.01, 0.03, (len(QUARTERS), 2)).cumsum(axis=0)
        df = pd.DataFrame(np.exp(logs) * [1.0, 0.6], columns=["revenue", "expense"])
        df = df.assign(bank=bank, quarter=QUARTERS, merged_banks=None, ytd_mismatch=False)
        df["interest_ytd"] = (0.7 * df["revenue"]).groupby(QUARTERS.year).cumsum()
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


HISTORY = make_history()
INTERVALS = pd.DataFrame(
    [
        ("PNC", "revenue", 3000.0, 3300.0, 2800.0, 3200.0, False),
        ("PNC", "expense", 2000.0, 1900.0, 1800.0, 2200.0, True),
    ],
    columns=["bank", "target", "forecast", "actual", "lower", "upper", "covered"],
).assign(method="arima_normal", horizon=1, quarter="2026Q3")
TABLE = variance_table(INTERVALS, "2026Q3")

GOOD = "## Overview\nPNC revenue was 3,300.\n\n## PNC\nRevenue beat the forecast by 300 (10.0%)."
BAD = GOOD.replace("300 (10.0%)", "417 (10.0%)")


def text(words, stop="end_turn"):
    return {"stop_reason": stop, "content": [{"type": "text", "text": words}]}


def call(name, **settings):
    block = {"type": "tool_use", "id": f"toolu_{name}", "name": name, "input": settings}
    return {"stop_reason": "tool_use", "content": [block]}


def scripted_claude(replies):
    """A real SDK client whose requests are saved and answered from a list."""
    requests = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        reply = replies[len(requests) - 1]
        usage = {"input_tokens": 1, "output_tokens": 1}
        message = {"id": "msg_1", "type": "message", "role": "assistant", "model": "test"}
        return httpx2.Response(200, json={**message, "usage": usage, **reply})

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(answer))
    client = anthropic.Anthropic(api_key="test", base_url="http://test", http_client=http)
    return client, requests


def test_agent_uses_its_tools_and_returns_a_checked_report():
    scenario = {"revenue_shock_pct": -10, "expense_shock_pct": 0, "crisis_quarters_pct": 0}
    client, requests = scripted_claude(
        [call("get_history", bank="PNC"), call("simulate_next_year", bank="PNC", **scenario)]
        + [text(GOOD)]
    )
    report = write_report(client, TABLE, HISTORY)
    assert "| PNC | revenue | 3,000 | 3,300 | +300 | +10.0% | favourable | NO |" in report
    assert GOOD in report
    history, simulation = (request["messages"][-1]["content"][0] for request in requests[1:])
    assert "PNC | 2026Q3 | revenue $" in history["content"]
    assert "revenue shock -10%" in simulation["content"]
    # Earlier messages are never edited, which Claude's thinking blocks require.
    assert requests[2]["messages"][: len(requests[1]["messages"])] == requests[1]["messages"]


def test_a_wrong_number_is_sent_back_and_must_be_fixed():
    client, requests = scripted_claude([text(BAD), text(GOOD)])
    report = write_report(client, TABLE, HISTORY)
    assert "417 in PNC is not in the data" in requests[1]["messages"][-1]["content"]
    assert "417" not in report


def test_no_report_if_the_numbers_are_never_fixed():
    client, requests = scripted_claude([text(BAD)] * 3)
    with pytest.raises(RuntimeError, match="417"):
        write_report(client, TABLE, HISTORY)
    assert len(requests) == 3


@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
def test_an_incomplete_reply_is_never_used(stop):
    client, _ = scripted_claude([text(GOOD, stop)])
    with pytest.raises(RuntimeError, match=stop):
        write_report(client, TABLE, HISTORY)


def test_a_bad_tool_call_is_reported_back_to_claude():
    client, requests = scripted_claude([call("get_history", bank="Lehman"), text(GOOD)])
    write_report(client, TABLE, HISTORY)
    result = requests[1]["messages"][-1]["content"][0]
    assert result["is_error"]
    assert "unknown bank" in result["content"]


def test_numbers_must_belong_to_the_bank_being_discussed():
    evidence = ["PNC | revenue 3,300 in 2026Q3", "Truist | revenue 5,000 in 2026Q2"]
    overview = "## Overview\nPNC had 3,300 and Truist 5,000.\n"
    assert check_commentary(overview + "## PNC\nIt was 3300 in 2026 Q3.", evidence) == []
    assert check_commentary(overview + "## PNC\nIt was 5,000.", evidence) == [
        "5000 in PNC is not in the data"
    ]
    assert check_commentary(overview + "## PNC\nIn 2026 Q2.", evidence)
    assert check_commentary(overview + "## Lehman\nNothing.", evidence)
    assert check_commentary("PNC had 3,300.", evidence)


def test_higher_expense_is_unfavourable():
    worse = INTERVALS.assign(actual=lambda df: df["forecast"] + 1)
    effect = variance_table(worse, "2026Q3").set_index("target")["effect"]
    assert effect.to_dict() == {"revenue": "favourable", "expense": "unfavourable"}


def test_history_shows_the_real_changes_and_blanks_unreliable_parts():
    history = HISTORY.copy()
    history.loc[history["quarter"] == "2026Q2", "merged_banks"] = "Another Bank"
    history.loc[history["quarter"] == "2026Q2", "ytd_mismatch"] = True
    lines = make_tools(history)["get_history"].call({"bank": "PNC"}).splitlines()
    revenue = history[history["bank"] == "PNC"].set_index("quarter")["revenue"]
    change = revenue["2026Q3"] - revenue["2025Q3"]
    assert f"revenue {change:+,.0f}m" in lines[-1]
    assert "net interest income not available" in lines[3]
    assert "Another Bank" in lines[3]
    assert "net interest income" not in lines[-2]
    assert "banks merged in: none" in lines[4]


def test_an_old_report_does_not_see_later_quarters():
    old = variance_table(INTERVALS.assign(quarter="2024Q4"), "2024Q4")
    client, requests = scripted_claude([call("get_history", bank="PNC"), text(GOOD)])
    write_report(client, old, HISTORY)
    shown = requests[1]["messages"][-1]["content"][0]["content"]
    assert "2024Q4" in shown
    assert "2025Q1" not in shown
