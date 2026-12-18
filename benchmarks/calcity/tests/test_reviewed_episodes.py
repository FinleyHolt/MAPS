"""The reviewed allowlist is derived from the shipped corpus and ground truth.

A corpus row is reviewed when its target position matches a position
``ground_truth.json`` lists within 0.2 m and ``withdrawn_episodes.json`` does
not name it. On the shipped
files that is the 1,029-episode set the Cal City arms are scored on, pinned
here by count and by the sha256 of the sorted ids.
"""

from __future__ import annotations

import hashlib
import os

from benchmarks.calcity.data_prep import reviewed
from benchmarks.calcity.data_prep.reviewed import reviewed_episode_ids
from benchmarks.calcity.paths import calcity_bench

# The corpus as this process's environment places it.
_SPLIT = calcity_bench(os.environ).split_path("calcity")

REVIEWED_N = 1029
REVIEWED_SHA256 = "fc550f3d4e5dec2c57945d5a211876391d2e9e23ec16a5a1d2ddcaa08e19d722"


def test_the_derivation_on_the_shipped_corpus_is_the_reviewed_set():
    ids = reviewed_episode_ids(_SPLIT)
    assert len(ids) == len(set(ids)) == REVIEWED_N
    assert hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() == REVIEWED_SHA256


def test_the_rows_no_mask_can_score_leave_the_reviewed_set():
    """The two rows that name no single object and the one with neither a mask nor a linked
    object leave the set, and so do the rows review withdrew; four whose masks were
    corrected in review stay in it."""
    ids = set(reviewed_episode_ids(_SPLIT))
    assert ids.isdisjoint({"calcity::610#609", "calcity::633#632", "calcity::99#98"})
    assert ids.isdisjoint({"calcity::37#36", "calcity::621#620", "calcity::770#769"})
    assert ids >= {"calcity::49#48", "calcity::135#134", "calcity::622#621", "calcity::2546#2545"}


def test_a_withdrawn_row_leaves_the_set_and_a_row_sharing_its_target_stays():
    """No withdrawn id is in the set, a row that shares a withdrawn row's target stays, and no reviewed
    row links an object: each one's shape is the mask drawn in the row."""
    import json

    withdrawn = json.loads(reviewed.WITHDRAWN.read_text())
    ids = set(reviewed_episode_ids(_SPLIT))
    assert len(withdrawn) == 42 and ids.isdisjoint(withdrawn)
    assert ids >= {"calcity::620#619", "calcity::3551#3550", "calcity::3310#3309"}
    rows = json.loads(_SPLIT.read_text())
    assert not any(rows[int(i.rpartition("#")[2])]["object_ids"] for i in ids)


def test_a_row_matches_only_within_the_tolerance(tmp_path, monkeypatch):
    import json

    corpus = tmp_path / "c.json"
    gt = tmp_path / "gt.json"
    row = {"area": "calcity", "descriptions": ["x"], "ann_ids": [0], "object_ids": [],
           "marker_positions": [], "trajectory": [[0.0, 0.0, 125.0]]}
    corpus.write_text(json.dumps([
        {**row, "ann_ids": [0], "target_positions": [[10.15, 20.0, 0.0]]},
        {**row, "ann_ids": [1], "target_positions": [[10.25, 20.0, 0.0]]},
    ]))
    gt.write_text(json.dumps(["calcity::10.0:20.0"]))
    monkeypatch.setattr(reviewed, "GROUND_TRUTH", gt)
    assert reviewed_episode_ids(corpus) == ["calcity::0#0"]
    withdrawn = tmp_path / "w.json"
    withdrawn.write_text(json.dumps(["calcity::0#0"]))
    monkeypatch.setattr(reviewed, "WITHDRAWN", withdrawn)
    assert reviewed_episode_ids(corpus) == []


def test_a_commit_inside_a_self_crossing_reviewed_mask_scores():
    """calcity::175#174's drawn mask crosses itself; a point inside a lobe (even-odd, the flight
    measures' test) is inside the mask as drawn."""
    import json

    from benchmarks.citynav.adapter import parse_episode
    from benchmarks.citynav.eval import score_arrival

    rows = json.loads(_SPLIT.read_text())
    ep = next(e for e in (parse_episode(r, row_index=i) for i, r in enumerate(rows))
              if e.episode_id == "calcity::175#174")
    row = score_arrival(criterion="shape", final_pos_xy=(3740.64, 5826.91), target_xy=ep.target_xy,
                        gt_polygon=ep.target_mask)
    assert row["SR"] == 1


def test_every_reviewed_row_names_its_intel_quality_or_none():
    """A row's ``intel_quality`` is its graded candidate count's class: G one, M two to five,
    P six or more; the hand-written rows no count was graded for carry none."""
    import json
    from collections import Counter

    from benchmarks.citynav.adapter import parse_episode

    rows = json.loads(_SPLIT.read_text())
    by_id = {e.episode_id: e for e in (parse_episode(r, row_index=i) for i, r in enumerate(rows))}
    assert Counter(by_id[e].intel_quality for e in reviewed_episode_ids(_SPLIT)) == {
        "G": 558, "M": 76, "P": 6, None: 389}
    assert {r.get("intel_quality") for r in rows} == {"G", "M", "P", None}
