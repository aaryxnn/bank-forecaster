"""Agent that explains actual results against forecasts: python -m bank_forecaster.agent

    variance table -> analyst <-> tools
                         |  ^
                         v  | numbers that do not match the data
                       check -> report

Code calculates every number. Claude decides which banks to look into, what to look up and
which scenarios to run, then writes the commentary. The check step compares each number in
that text with the data before anything is saved.
"""

import argparse
import re
from operator import add
from typing import Annotated, TypedDict

import anthropic
import pandas as pd
from anthropic import beta_tool
from langgraph.graph import END, START, StateGraph

from bank_forecaster.backtest import RESULTS
from bank_forecaster.fdic import BANKS, ytd_to_quarterly
from bank_forecaster.scenarios import fit_banks, load_history, run_scenario

MODEL = "claude-opus-5-6"
MAX_DRAFTS = 3
MAX_STEPS = 40  # stops a run that never finishes, and so limits its cost

SYSTEM = """You write the commentary for a quarterly variance report on 10 US banks. A variance is
the actual figure minus the forecast made one quarter earlier.

Choose the three banks whose variances most need explaining. For each one, look up its history
and run at least one scenario that is relevant to what you found. Then write the commentary in
Markdown: a "## Overview" section, then one section per bank headed "## <bank name>", using the
name exactly as given. Keep it under 500 words.

- Copy every number exactly as the data or a tool shows it. Do not calculate, round or convert
  numbers. A program checks each number in a bank's section against that bank's data.
- Do not use numbered lists.
- The data shows what changed, not why. Never state a cause as fact. If a merger or a jump is
  flagged, say so. Otherwise say the cause is not in the data.
- Scenario shocks are hypothetical. Say so, and do not call their results forecasts.
- Write for a finance manager, in plain English."""

CAVEATS = """## How to read this report

- The table is calculated by code. The commentary was written by an AI model. A program checked
  that each number in it appears in that bank's data, but not that the wording around it is right.
- Forecasts come from ARIMA(0,1,1), one quarter ahead. A 90% range should miss about 1 in 10.
- Figures cover the insured bank, not the whole holding company.
- Scenario shocks are assumptions. In scenarios with crisis quarters, most losses come from one
  past quarter: Huntington's 2009 Q1 goodwill charge."""


class State(TypedDict):
    messages: Annotated[list, add]  # the conversation with Claude, only ever added to
    evidence: Annotated[list[str], add]  # every line of data Claude was shown
    drafts: int
    problems: list[str]


def variance_table(intervals: pd.DataFrame, quarter: str) -> pd.DataFrame:
    """Actual against the one-quarter-ahead forecast for every bank and target."""
    chosen = (intervals["method"] == "arima_normal") & (intervals["horizon"] == 1)
    df = intervals[chosen & (intervals["quarter"] == quarter)].copy()
    if df.empty:
        raise ValueError(f"no forecasts for {quarter}")
    df["variance"] = df["actual"] - df["forecast"]
    df["variance_pct"] = 100 * df["variance"] / df["forecast"]
    # Higher revenue is good news. Higher expense is not.
    good = (df["variance"] > 0) == (df["target"] == "revenue")
    df["effect"] = good.map({True: "favourable", False: "unfavourable"})
    df["in_range"] = df["covered"].map({True: "yes", False: "NO"})
    return df.sort_values(["bank", "target"], ascending=[True, False])


def variance_lines(table: pd.DataFrame) -> list[str]:
    return [
        f"{row.bank} | {row.target} | forecast ${row.forecast:,.0f}m | actual ${row.actual:,.0f}m"
        f" | variance {row.variance:+,.0f}m ({row.variance_pct:+.1f}%) | {row.effect}"
        f" | 90% range ${row.lower:,.0f}m to ${row.upper:,.0f}m | inside range: {row.in_range}"
        for row in table.itertuples()
    ]


def history_lines(history: pd.DataFrame, bank: str) -> list[str]:
    """The last five quarters, and what changed. Every line starts with the bank's name."""
    df = history[history["bank"] == bank].set_index("quarter")
    # Subtracting year-to-date figures fails in some merger quarters, so blank those.
    interest = ytd_to_quarterly(df["interest_ytd"]).mask(df["ytd_mismatch"])
    df = pd.DataFrame(
        {
            "revenue": df["revenue"],
            "net interest income": interest,
            "noninterest income": df["revenue"] - interest,
            "expense": df["expense"],
            "merged": df["merged_banks"],
        }
    ).tail(5)
    amounts = df.drop(columns="merged")

    lines = []
    for quarter, row in amounts.iterrows():
        values = ", ".join(f"{name} {money(value)}" for name, value in row.items())
        merged = df.loc[quarter, "merged"]
        merged = "none" if pd.isna(merged) else merged
        lines.append(f"{bank} | {quarter} | {values} | banks merged in: {merged}")
    now = amounts.iloc[-1]
    for label, before in (("a quarter", amounts.iloc[-2]), ("a year", amounts.iloc[0])):
        change, percent = now - before, 100 * (now / before - 1)
        changes = ", ".join(
            f"{name} {change[name]:+,.0f}m ({percent[name]:+.1f}%)"
            for name in change.dropna().index
        )
        lines.append(f"{bank} | change from {before.name} ({label} earlier) | {changes}")
    return lines


def money(value: float) -> str:
    return "not available" if pd.isna(value) else f"${value:,.0f}m"


def make_tools(history: pd.DataFrame) -> dict:
    """The two tools Claude can call. The docstrings tell Claude how to use them."""
    models = fit_banks(history)

    def check_bank(bank: str) -> None:
        if bank not in models:
            raise ValueError(f"unknown bank {bank!r}. Choose from: {', '.join(models)}")

    @beta_tool
    def get_history(bank: str) -> str:
        """Get a bank's last five quarters: revenue, its two parts, expense and mergers.

        Args:
            bank: Bank name exactly as shown in the variance table.
        """
        check_bank(bank)
        return "\n".join(history_lines(history, bank))

    @beta_tool
    def simulate_next_year(
        bank: str, revenue_shock_pct: float, expense_shock_pct: float, crisis_quarters_pct: float
    ) -> str:
        """Simulate a bank's total revenue and expense over the next four quarters.

        Use zero for all three settings to get the baseline to compare against.

        Args:
            bank: Bank name exactly as shown in the variance table.
            revenue_shock_pct: Lasting change in revenue, from -50 to 50. -10 means 10% lower.
            expense_shock_pct: Lasting change in expense, from -50 to 50.
            crisis_quarters_pct: Share of quarters as volatile as 2008-09 and 2020, 0 to 100.
        """
        check_bank(bank)
        if max(abs(revenue_shock_pct), abs(expense_shock_pct)) > 50:
            raise ValueError("shocks must be between -50 and 50")
        if not 0 <= crisis_quarters_pct <= 100:
            raise ValueError("crisis_quarters_pct must be between 0 and 100")
        result = run_scenario(
            models[bank],
            revenue_shock=revenue_shock_pct / 100,
            expense_shock=expense_shock_pct / 100,
            stress_probability=crisis_quarters_pct / 100,
        )
        return (
            f"{bank} | hypothetical next four quarters with revenue shock {revenue_shock_pct:+g}%,"
            f" expense shock {expense_shock_pct:+g}%, crisis quarters {crisis_quarters_pct:g}%"
            f" | median revenue ${result['revenue_median']:,.0f}m"
            f" | median expense ${result['expense_median']:,.0f}m"
            f" | revenue minus expense: median {result['net_median']:,.0f}m,"
            f" 10th percentile {result['net_p10']:,.0f}m, 90th percentile {result['net_p90']:,.0f}m"
            f" | chance expense exceeds revenue"
            f" {100 * result['chance_expense_exceeds_revenue']:.1f}%"
        )

    return {tool.name: tool for tool in (get_history, simulate_next_year)}


NUMBER = re.compile(r"\d{4} ?Q\d|\d+(?:,\d{3})*(?:\.\d+)?")


def numbers(text: str) -> set[str]:
    """Quarters like 2026Q3 and plain numbers, written one way so they can be compared."""
    found = (match.replace(" ", "").replace(",", "") for match in NUMBER.findall(text))
    return {number if "Q" in number else f"{float(number):g}" for number in found}


def check_commentary(commentary: str, evidence: list[str]) -> list[str]:
    """Numbers and headings in the commentary that the data does not support.

    shortcut: this ignores signs and wording, so "rose 5%" passes when the data says -5%.
    Upgrade by having Claude return each claim as structured data.
    """
    before, *sections = re.split(r"^## +", commentary, flags=re.MULTILINE)
    problems = ["Text before the first heading"] if before.strip() else []
    names = [section.partition("\n")[0].strip() for section in sections]
    if names[:1] != ["Overview"] or len(names) < 2:
        problems.append('The commentary needs an "## Overview" section, then one per bank')
    for name, section in zip(names, sections, strict=True):
        if name == "Overview":
            allowed = evidence
        elif name in BANKS.values():
            allowed = [line for line in evidence if line.startswith(f"{name} |")]
        else:
            problems.append(f'"{name}" is not a bank in this report')
            continue
        unknown = numbers(section) - numbers("\n".join(allowed))
        problems += [f"{number} in {name} is not in the data" for number in sorted(unknown)]
    return problems


def build_graph(client: anthropic.Anthropic, tools: dict):
    def analyst(state: State) -> dict:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16_000,
            system=SYSTEM,
            output_config={"effort": "medium"},
            tools=list(tools.values()),
            messages=state["messages"],
            # If a safety filter wrongly declines, let another Claude model answer.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason not in ("tool_use", "end_turn"):
            raise RuntimeError(f"Claude stopped early: {response.stop_reason}")
        return {"messages": [{"role": "assistant", "content": response.content}]}

    def run_tools(state: State) -> dict:
        results, evidence = [], []
        for block in state["messages"][-1]["content"]:
            if block.type != "tool_use":
                continue
            result = {"type": "tool_result", "tool_use_id": block.id}
            try:
                output = tools[block.name].call(block.input)
                evidence += output.splitlines()
            except (KeyError, ValueError) as error:  # tell Claude, so it can correct the call
                output = f"Error: {error}"
                result["is_error"] = True
            results.append({**result, "content": output})
        return {"messages": [{"role": "user", "content": results}], "evidence": evidence}

    def check(state: State) -> dict:
        problems = check_commentary(commentary_in(state), state["evidence"])
        update = {"problems": problems, "drafts": state["drafts"] + 1}
        if problems:
            request = "Fix these problems and send the whole commentary again:\n"
            text = request + "\n".join(f"- {problem}" for problem in problems)
            update["messages"] = [{"role": "user", "content": text}]
        return update

    def after_analyst(state: State) -> str:
        blocks = state["messages"][-1]["content"]
        return "tools" if any(block.type == "tool_use" for block in blocks) else "check"

    def after_check(state: State) -> str:
        return "analyst" if state["problems"] and state["drafts"] < MAX_DRAFTS else END

    graph = StateGraph(State)
    graph.add_node("analyst", analyst)
    graph.add_node("tools", run_tools)
    graph.add_node("check", check)
    graph.add_edge(START, "analyst")
    graph.add_conditional_edges("analyst", after_analyst, ["tools", "check"])
    graph.add_edge("tools", "analyst")
    graph.add_conditional_edges("check", after_check, ["analyst", END])
    return graph.compile()


def commentary_in(state: State) -> str:
    """The text of Claude's latest reply."""
    reply = next(m for m in reversed(state["messages"]) if m["role"] == "assistant")
    return "".join(block.text for block in reply["content"] if block.type == "text").strip()


def write_report(client: anthropic.Anthropic, table: pd.DataFrame, history: pd.DataFrame) -> str:
    """Run the agent and return the finished report. Raise if its numbers never match."""
    quarter = table["quarter"].iloc[0]
    lines = variance_lines(table)
    request = f"Variances for {quarter}, in millions of dollars:\n" + "\n".join(lines)
    # Leave out later quarters, so an old report only uses what was known then.
    tools = make_tools(history[history["quarter"] <= pd.Period(quarter)])
    state = build_graph(client, tools).invoke(
        {"messages": [{"role": "user", "content": request}], "evidence": lines, "drafts": 0},
        {"recursion_limit": MAX_STEPS},
    )
    if state["problems"]:
        raise RuntimeError(f"No report after {MAX_DRAFTS} drafts: {state['problems']}")

    header = "| Bank | Target | Forecast | Actual | Variance | % | Effect | Inside 90% range |"
    rows = [
        f"| {row.bank} | {row.target} | {row.forecast:,.0f} | {row.actual:,.0f}"
        f" | {row.variance:+,.0f} | {row.variance_pct:+.1f}% | {row.effect} | {row.in_range} |"
        for row in table.itertuples()
    ]
    return "\n".join(
        [f"# Variance report, {quarter}", "", "Amounts are in millions of dollars.", ""]
        + [header, "|---|---|--:|--:|--:|--:|---|---|", *rows, ""]
        + [commentary_in(state), "", CAVEATS, ""]
    )


def main() -> None:
    intervals = pd.read_csv(RESULTS / "intervals.csv")
    parser = argparse.ArgumentParser(description="Write the variance report for one quarter.")
    parser.add_argument("--quarter", default=intervals["quarter"].max(), help="such as 2026Q3")
    quarter = parser.parse_args().quarter

    report = write_report(anthropic.Anthropic(), variance_table(intervals, quarter), load_history())
    path = RESULTS / "reports" / f"variance_{quarter}.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
