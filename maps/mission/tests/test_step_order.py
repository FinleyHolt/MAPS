"""The ``order`` withhold: six steps in the harness's order, each running its
own calls; the last step's go_to is the answer."""

from __future__ import annotations

import json

import pytest

from maps import withhold
from maps.mission.step_order import RETURNS, STEPS
from maps.mission.tests.fakes import drive, run, tool_results, withhold_for_test


def _steps(transcript):
    return [(e["step"], e["opened_by"]) for e in transcript if e["kind"] == "step"]


def _step_turns(fr):
    """Every step opening served, from a user turn or a block's result."""
    said = []
    for m in fr.messages:
        text = str(m["content"])
        if m["role"] == "tool":
            text = json.loads(text).get("step") or ""
        elif m["role"] != "user":
            continue
        if "[Step " in text:
            said.append(text[text.index("[Step "):])
    return said


def test_the_steps_run_in_order_and_the_last_go_to_ends_the_mission(monkeypatch):
    withhold_for_test(monkeypatch, "order")
    log: list = []
    reply, fr, flights, declared = drive([
        [run('look_for("car")')],
        [run('d = find("depot")')], "ready",
        [run("explore(d)")],
        [run('c = find("car")')], "ranked",
        "judged",
        [run("go_to(\"stop_000\")")],
        [run("go_to(prior_2)")],         # never reached: the mission has ended
    ], transcript=log)
    assert reply.ended_by == "answer"
    assert _steps(log) == [(1, "start"), (2, "call"), (3, "reply"), (4, "call"),
                           (5, "reply"), (6, "reply")]
    assert declared and len(flights) == 2
    said = _step_turns(fr)
    assert [s.split(":")[0] for s in said] == [f"[Step {n} of 6" for n in range(1, 7)]
    assert f"{RETURNS} of {RETURNS} returns left" in said[-1]
    assert all("error" not in r for r in tool_results(fr))


def test_a_call_from_another_step_is_refused_and_flies_nothing(monkeypatch):
    withhold_for_test(monkeypatch, "order")
    log: list = []
    _, fr, flights, _ = drive([
        [run('look_for("car")\ngo_to(prior_7)')],
        [run("look(prior_7)")],
    ], turn_cap=2, transcript=log)
    first, second = tool_results(fr)[:2]
    assert "go_to() does not run in step 1" in first["error"], first
    assert "look() does not run in step 2" in second["error"], second
    assert "it runs in step 5" in second["error"] and "step 2 ends when you reply" in second["error"]
    assert "it runs in step 6" in first["error"] and "ends when its look_for" in first["error"]
    assert [(e["step"], e["call"]) for e in log if e["kind"] == "step_refused"] == [(1, "go_to"), (2, "look")]
    assert flights == []


def test_a_reply_at_the_last_step_returns_for_another_pass_at_most_twice(monkeypatch):
    withhold_for_test(monkeypatch, "order")
    def one_round(place):
        return ["ready", [run(f"explore({place})")], "ranked", "judged", "none fits"]
    log: list = []
    reply, fr, flights, _ = drive(
        [[run('look_for("car")')]] + one_round("prior_7")
        + ["keep them"] + one_round('"stop_000"')
        + [[run('look_for("truck")')]] + one_round('"stop_000"') + ["still none"],
        transcript=log)
    assert reply.ended_by == "no_answer"
    opened = _steps(log)
    assert [s for s, why in opened if why == "return"] == [1] * RETURNS
    assert sum("The search has returned here" in t for t in _step_turns(fr)) == RETURNS
    assert len(flights) == RETURNS + 1
    assert "No returns are left" in _step_turns(fr)[-1]
    assert fr.messages[-2]["content"].startswith("[Repair] No returns are left")


def test_a_step_whose_turns_are_spent_gives_way_to_the_next(monkeypatch):
    withhold_for_test(monkeypatch, "order")
    log: list = []
    drive([[run('look_for("car")')]] + [[run('find("depot")')]] * STEPS[1].turns
          + [[run("explore(prior_7)")]], transcript=log, turn_cap=STEPS[1].turns + 2)
    assert _steps(log)[:4] == [(1, "start"), (2, "call"), (3, "turns"), (4, "call")]


def test_a_step_waiting_on_its_act_nudges_a_reply_once_then_moves_on(monkeypatch):
    withhold_for_test(monkeypatch, "order")
    log: list = []
    _, fr, _, declared = drive(["no classes", "none"], transcript=log, turn_cap=2)
    assert _steps(log)[:2] == [(1, "start"), (2, "turns")] and not declared
    assert any(str(m["content"]).startswith("[Repair] This step ends when look_for")
               for m in fr.messages)


def test_with_nothing_withheld_no_step_is_opened():
    log: list = []
    reply, fr, flights, _ = drive(
        [[run('look_for("car")\ngo_to(prior_7)')], "done"], transcript=log)
    assert reply.ended_by == "reply" and len(flights) == 1
    assert not _steps(log) and not _step_turns(fr)


def test_order_is_withheld_alone():
    with pytest.raises(ValueError, match="order stands alone"):
        withhold.check(["order", "look"])


def test_the_next_steps_own_call_ends_a_reply_ended_step(monkeypatch):
    withhold_for_test(monkeypatch, "order")
    log: list = []
    reply, fr, flights, _ = drive([
        [run('look_for("car")')],
        [run("explore(prior_7)")],          # step 2 -> 3, flies, -> 4
        [run('look("stop_000")')],           # step 4 -> 5
        [run('go_to("stop_000")')],          # step 5 -> 6, the answer
    ], transcript=log)
    assert reply.ended_by == "answer"
    assert _steps(log) == [(1, "start"), (2, "call"), (3, "next_call"), (4, "call"),
                           (5, "next_call"), (6, "next_call")]
    said = _step_turns(fr)
    assert said[2].startswith("[Step 3 of 6") and "\n\n[Step 4 of 6" in said[2]


def test_code_sent_as_text_ends_no_step_and_an_empty_block_is_a_reply(monkeypatch):
    withhold_for_test(monkeypatch, "order")
    log: list = []
    reply, fr, flights, _ = drive([
        [run('look_for("car")')],
        "```python\nr = find(\"depot\")\nprint(r.order(nearest=r))\n```",   # text: step 2 stays
        [run("# no call: ending step 2")],                                    # empty block: the reply
        [run("explore(prior_7)")],
    ], transcript=log, turn_cap=5)
    assert _steps(log)[:4] == [(1, "start"), (2, "call"), (3, "reply"), (4, "call")]
    assert any(m["content"].startswith("[Repair] Your turn holds code written as text")
               for m in fr.messages if m["role"] == "user")


def test_a_step_a_call_opens_adds_no_user_turn(monkeypatch):
    withhold_for_test(monkeypatch, "order")
    reply, fr, flights, _ = drive([
        [run('look_for("car")')],
        [run("explore(prior_7)")],
        [run('look("stop_000")')],
        [run('go_to("stop_000")')],
    ])
    assert reply.ended_by == "answer"
    users = [m for m in fr.messages if m["role"] == "user"]
    # The instruction's turn carries step 1; every later step rides a result.
    assert sum("[Step " in str(m["content"]) for m in users) == 1
    assert "[Step 1 of 6" in users[0]["content"] and not users[0]["content"].startswith("[Step")
    assert [r["step"].split(":")[0] for r in tool_results(fr) if "step" in r] == [
        "[Step 2 of 6", "[Step 3 of 6", "[Step 5 of 6"]
