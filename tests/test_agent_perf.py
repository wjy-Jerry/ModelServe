"""CPU tests for the performance protocol and deterministic workload."""
from collections import deque

from scripts.agent_perf import metrics, qualify, select_shortest
from scripts.agent_workload import build


def test_workload_preserves_timing_transcripts_and_group_identity():
    rows = build(lambda messages: list(range(len(messages))))
    assert len(rows) == len({row["id"] for row in rows}) == 144
    assert all(a["at_s"] <= b["at_s"] for a, b in zip(rows, rows[1:]))
    session = [row for row in rows if row["session"] == "0-0"]
    assert [row["turn"] for row in session] == [1, 2, 3]
    assert session[1]["messages"][0] == session[0]["messages"][0]
    assert any("Tool observation:" in m["content"] for m in session[2]["messages"])
    assert {row["output"] for row in rows} == {12, 48}


def test_scheduling_is_stable_for_equal_lengths():
    long = {"prompt": [1, 2], "output": 12, "at_s": .01}
    first_short = {"prompt": [1], "output": 1, "at_s": .02}
    late_short = {"prompt": [2], "output": 1, "at_s": .03}
    queue = deque([long, first_short, late_short])
    assert select_shortest(queue) is first_short
    assert list(queue) == [long, late_short]


def test_metrics_aggregate_replicas_and_ignore_gauges():
    data = (
        'vllm:prefix_cache_hits_total{engine="0"} 12\n'
        'vllm:prefix_cache_hits_total{engine="1"} 5\n'
        'vllm:kv_cache_usage_perc 0.3\n'
    )
    assert metrics(data) == {"vllm:prefix_cache_hits": 17}


def test_expected_identifier_boundary():
    req = {"id": "a", "size": "short", "tenant": "interactive", "turn": 2, "expected": "DOCK-A0"}
    run = {"summary": {}, "requests": [{"id": "a", "generated_text": " DOCK-A01 "}]}
    qualify(run, [req])
    assert not run["requests"][0]["exact_id"]
    assert run["summary"]["expected_id_prefix"] == 0
