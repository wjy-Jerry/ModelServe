"""CPU tests for the performance protocol and deterministic workload."""
import asyncio
from collections import deque
import json

import pytest

from modelserve.admission import Admission
from scripts.agent_perf import metrics, qualify, select_shortest
from scripts.agent_workload import build
from scripts.profile_vllm_trace import aggregate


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
    run = {"summary": {}, "requests": [{"id": "a", "status": "ok", "generated_text": " DOCK-A01 "}]}
    qualify(run, [req])
    assert not run["requests"][0]["exact_id"]
    assert run["summary"]["expected_id_prefix"] == 0


def test_profiler_keeps_host_annotations_separate_from_device_activity(tmp_path):
    trace = tmp_path / "profile.json"
    trace.write_text(json.dumps({"traceEvents": [
        {"cat": "user_annotation", "name": "Forward", "dur": 50},
        {"cat": "kernel", "name": "cuda_1", "dur": 10},
        {"cat": "kernel", "name": "cuda_1", "dur": 13},
        {"cat": "gpu_memcpy", "name": "copy", "dur": 2},
        {"cat": "cuda_runtime", "name": "cudaStreamSynchronize", "dur": 11},
    ]}), encoding="utf-8")
    report = aggregate(trace)
    assert report["runner_annotation_total_us"] == {"Forward": 50}
    assert report["activity_total_us"] == {"kernel": 23, "gpu_memcpy": 2, "cuda_runtime": 11}
    assert report["top_kernels_by_us"] == [("cuda_1", 23)]


def test_cancelled_fifo_handoff_keeps_capacity_available():
    async def exercise():
        queue = Admission(1, 1)
        await queue.acquire(1)
        waiting = asyncio.create_task(queue.acquire(1))
        await asyncio.sleep(0)
        assert len(queue.waiters) == 1
        queue.release()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert queue.active == 0
        await queue.acquire(1)
        queue.release()

    asyncio.run(exercise())
