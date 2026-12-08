"""The ``order`` withhold: the mission as six steps in an order the harness
owns. Each step runs its own calls and refuses the rest, a ``[Step]`` user
turn opens it, and it ends on its one act (``look_for``, the ``explore``
pass, the answering ``go_to``), on a plain reply, on the next step's own
call, or when its turns are spent. The model still writes every block; what comes next is not its
choice."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Callable

from maps.library.block_scan import looks_like_code

# Reads of the world state; ``distance`` and the rows' own methods run in
# every step.
_QUERY = ("find", "intersection", "ends_of", "more_of")
_MAP = (*_QUERY, "show_map", "stand")

#: Every call a step can refuse.
GATED = frozenset((*_MAP, "look_for", "explore", "look", "go_to"))

#: Returns from the last step to ``RETURN_TO`` for another pass.
RETURNS = 2
RETURN_TO = 0


@dataclass(frozen=True)
class Step:
    title: str
    calls: tuple[str, ...]
    # Model turns the step may take before the next one opens.
    turns: int
    # The call whose landing ends the step; None: a plain reply ends it.
    ends_on: str | None
    says: str


_MAP_SAYS = ("find, intersection, ends_of, more_of, show_map and stand, with "
             ".filter, .order and distance on their rows")

STEPS: tuple[Step, ...] = (
    Step("set up the detector", ("look_for",), 2, "look_for",
         "Call the run tool with one block calling look_for(...) with every class the "
         "instruction names: the thing itself and everything it is described "
         "relative to. Only look_for runs in this step, and you have up to "
         "{turns} blocks for it.{again}"),
    Step("search the map", _MAP, 17, None,
         "Find the landmarks and places the instruction names on the map and "
         "settle which place a pass should cover. This step runs "
         + _MAP_SAYS + "; nothing flies and nothing is looked at yet. You "
         "have up to {turns} blocks. To end this step, reply in plain text with "
         "no tool call when you are ready to fly, or send the explore(...) "
         "block itself: either opens step 3."),
    Step("fly one pass", (*_QUERY, "explore"), 3, "explore",
         "Call the run tool with one explore(...) over the place you chose: a row, a set (one "
         "pass over its union) or a name. This step runs explore once, with "
         "find, intersection, ends_of and more_of to name the place. It ends "
         "when the pass has flown, and you have up to {turns} blocks to fly "
         "it; with none flown, the search moves on without a pass."),
    Step("query what the pass detected", _MAP, 16, None,
         "{passed} Filter and rank them against the "
         "instruction: find(...) with nearest=, near=, within=, color= and "
         "the side cuts, then .filter and .order. This step runs "
         + _MAP_SAYS + "; look() is the next step. You have up to {turns} "
         "blocks. To end this step, reply in plain text with no tool call "
         "when you hold your best candidates, or send the first look(...) "
         "block: either opens step 5."),
    Step("look closely", (*_MAP, "look"), 16, None,
         "look(...) at the top few candidates and judge which one fits every "
         "word of the instruction. This step runs look, and the map calls to "
         "slice or re-rank what you look at. You have up to {turns} blocks. To "
         "end this step, reply in plain text with no tool call when you have "
         "judged them, or send the go_to(...) block that answers: either "
         "opens step 6."),
    Step("answer or return", (*_QUERY, "go_to"), 3, "go_to",
         "If one candidate is the object, go_to(<its row>): that flight is "
         "your answer and it ends the mission. You have up to {turns} blocks "
         "here. {else_}"),
)

_RETURN_SAYS = ("If none fits, reply in plain text with no tool call instead "
                "and the search returns to step {to} for another pass "
                "({left} of {of} returns left).")
_AGAIN_SAYS = (" The search has returned here {why}: the classes named so far "
               "still stand. look_for(...) again to name others, or reply in "
               "plain text with no tool call to keep them.")
_RETURNED = {"return": "at your reply",
             "turns": "because step 6's blocks were spent with no answer"}
_PASSED = {True: "The pass's detections are rows.",
           False: "No pass flew in step 3, so there are no fresh detections; "
                  "the next pass comes after a step 6 reply returns the "
                  "search. Rows from the map and any earlier pass still stand."}

#: The next step's own call, which ends a reply-ended step as a reply does.
_NEXT_ACT = {1: "explore", 3: "look", 4: "go_to"}

CODE_TEXT_NUDGE = (
    "Your turn holds code written as text, so nothing ran. To run it, make a "
    "tool call to run with that code as its code argument. A reply in plain "
    "words, with no code in it, ends the step.")
_NO_RETURN_SAYS = ("No returns are left, so answer now: go_to the row that "
                   "fits best.")

_NEEDS = {
    "look_for": "This step ends when look_for(...) has named at least one "
                "class; a reply names none. Send the look_for block.",
    "explore": "This step ends when one explore(...) has flown; a reply "
               "flies nothing. Send the explore block.",
    "go_to": "No returns are left and a reply answers nothing: only "
             "go_to(<row>) does. Send the go_to block.",
}


_CODE_LINE_RE = re.compile(
    r"(?m)^\s*(?:run\s*\(|[A-Za-z_][\w.\[\]\"']*\s*=\s*[\w.]+\(|"
    r"(?:look_for|find|intersection|ends_of|more_of|show_map|stand|explore|"
    r"look|go_to|print)\s*\()")


def code_text(content: str) -> bool:
    """A text turn that is code and not a reply: a fenced block, a block of
    the surface, or a line that opens with a call or an assignment from one."""
    t = str(content or "")
    return "```" in t or looks_like_code(t.strip()) or bool(_CODE_LINE_RE.search(t))


def no_statement(tool_call: dict) -> bool:
    """A ``run`` call whose block holds no statement: comments or nothing."""
    try:
        code = json.loads(tool_call["function"]["arguments"]).get("code") or ""
        return not ast.parse(code).body
    except (KeyError, TypeError, ValueError, SyntaxError):
        return False


class StepOrder:
    """Where one mission stands in :data:`STEPS`. ``on_block`` and
    ``on_reply`` take each model turn and return what the loop does next:
    None (the step goes on), ``("say", text)`` (a step opens), ``("nudge",
    text)`` or ``("end", ended_by)``."""

    def __init__(self, flights: Callable[[], int],
                 log: Callable[..., None] = lambda *a, **k: None):
        self._flights = flights
        self._log = log
        self.i = -1
        self.returns = 0
        self.turns = 0
        self._nudged = False
        self._flown_at_open = 0
        self._passed = False
        # [Step] texts of steps a call opened inside the running block.
        self._opened: list[str] = []

    def start(self) -> str:
        """Open step 1; the text of its ``[Step]`` turn."""
        return self._open(0, "start")[1]

    @property
    def step(self) -> Step:
        return STEPS[self.i]

    @property
    def _last(self) -> bool:
        return self.i == len(STEPS) - 1

    def _flew(self) -> bool:
        return self._flights() > self._flown_at_open

    def refusal(self, name: str) -> str | None:
        """Why ``name`` does not run now, or None when it does."""
        if name not in GATED:
            return None
        n, step = self.i + 1, self.step
        if name not in step.calls and _NEXT_ACT.get(self.i) == name:
            # The next step's own call ends this step as a reply would, and
            # runs in the step it opens.
            self._opened.append(self._open(self.i + 1, "next_call")[1])
            return self.refusal(name)
        if name not in step.calls:
            # The step that runs it, the next one on from here first.
            m = next(j % len(STEPS) for j in range(self.i + 1, self.i + len(STEPS))
                     if name in STEPS[j % len(STEPS)].calls)
            on = (f"step {n} ends when you reply in plain text with no tool "
                  "call" if step.ends_on is None else
                  f"step {n} ends when its {step.ends_on}(...) has run")
            self._log("step_refused", step=n, call=name, why="other_step")
            # One sentence: a repeated rejection is served as its first.
            return (f"{name}() does not run in step {n} ({step.title}): it "
                    f"runs in step {m + 1} ({STEPS[m].title}), and {on}. "
                    f"This step runs {', '.join(step.calls)}.")
        if name == step.ends_on and name != "look_for" and self._flew():
            self._log("step_refused", step=n, call=name, why="flew_once")
            return (f"step {n} flies once and it has flown; this {name}() "
                    "did not run.")
        return None

    def _open(self, i: int, why: str) -> tuple[str, str]:
        self.i, self.turns, self._nudged = i, 0, False
        self._flown_at_open = self._flights()
        self._log("step", step=i + 1, title=self.step.title, opened_by=why,
                  returns_used=self.returns)
        left = RETURNS - self.returns
        else_ = (_RETURN_SAYS.format(to=RETURN_TO + 1, left=left, of=RETURNS)
                 if left else _NO_RETURN_SAYS)
        again = (_AGAIN_SAYS.format(why=_RETURNED.get(why, "")).replace("  ", " ")
                 if self.returns else "")
        return "say", (f"[Step {i + 1} of {len(STEPS)}: {self.step.title}] "
                       + self.step.says.format(
                           turns=self.step.turns, else_=else_, again=again,
                           passed=_PASSED[self._passed]))

    def _next(self, why: str) -> tuple[str, str]:
        if not self._last:
            return self._open(self.i + 1, why)
        if self.returns < RETURNS:
            self.returns += 1
            self._passed = False
            return self._open(RETURN_TO, "return" if why == "reply" else why)
        return "end", "no_answer"

    def on_block(self, *, watching: bool, empty: bool = False) -> tuple[str, str] | None:
        """A turn of tool calls ran. ``empty``: its blocks held no statement,
        which a reply-ended step reads as the reply."""
        verdict = (self.on_reply() if empty and self.step.ends_on is None
                   else self._on_block(watching))
        opened, self._opened = self._opened, []
        if verdict and (verdict[0] == "end" or (verdict[0] == "nudge" and not opened)):
            return verdict
        said = opened + ([verdict[1]] if verdict else [])
        return ("say", "\n\n".join(said)) if said else None

    def on_code_text(self) -> tuple[str, str]:
        """A text turn that is code: nothing ran, and it ends no step."""
        self.turns += 1
        if self.turns >= self.step.turns:
            return self._next("turns")
        self._log("step_repair", step=self.i + 1, why="code_text")
        return "nudge", CODE_TEXT_NUDGE

    def _on_block(self, watching: bool) -> tuple[str, str] | None:
        self.turns += 1
        on = self.step.ends_on
        if on == "go_to" and self._flew():
            return "end", "answer"
        if on == "explore" and self._flew():
            self._passed = True
            return self._next("call")
        if on == "look_for" and watching:
            return self._next("call")
        return self._next("turns") if self.turns >= self.step.turns else None

    def on_reply(self) -> tuple[str, str]:
        """A plain reply arrived: it ends an open step, keeps the classes at a
        returned step 1 and asks the last one for a return; a step waiting on its act is nudged once."""
        self.turns += 1
        on = self.step.ends_on
        if (on is None or (self._last and self.returns < RETURNS)
                or (on == "look_for" and self.returns)):
            return self._next("reply")
        if not self._nudged and self.turns < self.step.turns:
            self._nudged = True
            self._log("step_repair", step=self.i + 1, why="reply_before_act")
            return "nudge", _NEEDS[on]
        return self._next("turns")
