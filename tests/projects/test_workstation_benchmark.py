"""Check offline timing fixtures and replay archived workstation measurements."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from projects.image_text_retrieval import workstation_benchmark as benchmark
from projects.image_text_retrieval.caption_generation import MODEL_ID, MODEL_REVISION, DECODE, run_experiment
from projects.image_text_retrieval.coco import build_manifest, sha256_file

ROOT = Path(__file__).resolve().parents[2]


class Captioner:
    metadata = dict(model_id=MODEL_ID, revision=MODEL_REVISION, decode=DECODE.copy(),
                    kind="fixture, not BLIP")

    def __init__(self):
        self.calls = 0

    def caption(self, image):
        self.calls += 1
        return dict(caption="fixture", token_ids=[1, 2], seconds=999)


@pytest.fixture
def workload():
    return [dict(image_id=1, condition=name, image=Image.new("RGB", (10, 10)),
                 expected=dict(caption="fixture", token_ids=[1, 2]))
            for name in ("original", "low_detail")]


def test_warmup_is_excluded_and_conditions_are_not_mixed(workload, monkeypatch):
    monkeypatch.setattr(benchmark, "process_memory", lambda: {"VmRSS_bytes": 100, "VmHWM_bytes": 200})
    times = iter([0, 1, 2, 4, 5, 8, 9, 13])
    captioner = Captioner()
    result = benchmark.measure_workload(workload, captioner, warmup=2, repeats=2,
                                         clock=lambda: next(times))
    assert captioner.calls == 6 and len(result["records"]) == 4
    assert [r["seconds"] for r in result["records"]] == [1, 2, 3, 4]
    assert result["latency"]["original"]["median_seconds"] == 2
    assert result["latency"]["low_detail"]["p95_seconds"] == pytest.approx(3.9)
    assert result["consistency"]["caption_matches"] == 4
    assert result["consistency"]["token_matches"] == 4


def test_output_mismatch_is_recorded_not_reported_as_accuracy(workload, monkeypatch):
    monkeypatch.setattr(benchmark, "process_memory", lambda: {})
    workload[0]["expected"]["token_ids"] = [9]
    result = benchmark.measure_workload(workload, Captioner(), warmup=1, repeats=2)
    assert result["consistency"]["caption_matches"] == 4
    assert result["consistency"]["token_matches"] == 2
    assert "not factual accuracy" in result["consistency"]["meaning"]


def test_linux_memory_units_and_missing_fields():
    assert benchmark.parse_memory_status("VmRSS: 10 kB\nVmHWM: 20 kB\nThreads: 2") == {
        "VmRSS_bytes": 10240, "VmHWM_bytes": 20480}
    for text in ("VmRSS: 10 kB", "VmRSS: 10 MB\nVmHWM: 20 kB"):
        with pytest.raises(ValueError):
            benchmark.parse_memory_status(text)


@pytest.mark.parametrize("values", [[], [float('nan')], [float('inf')], [-1], [[1, 2]]])
def test_invalid_durations_rejected(values):
    with pytest.raises(ValueError):
        benchmark.latency_statistics(values)


@pytest.mark.parametrize("warmup,repeats", [(0, 2), (True, 2), (1, 1), (1, 2.5)])
def test_invalid_protocol_rejected(workload, warmup, repeats):
    with pytest.raises(ValueError):
        benchmark.measure_workload(workload, Captioner(), warmup, repeats)


def test_verified_pixels_and_reference_identity_are_required(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    data = {"licenses": [{"id": 4, "url": "https://creativecommons.org/licenses/by/2.0/"}],
            "images": [], "annotations": []}
    for identifier in (1, 2):
        name = f"{identifier:012d}.jpg"
        Image.fromarray(np.full((20, 30, 3), identifier*50, dtype='uint8')).save(image_root / name)
        data["images"].append(dict(id=identifier, file_name=name, license=4))
        data["annotations"].extend(dict(id=identifier*10+i, image_id=identifier, caption=f"text {i}") for i in range(5))
    source, manifest, reference = (tmp_path / name for name in ("source.json", "manifest.json", "reference.json"))
    source.write_text(json.dumps(data))
    manifest.write_text(json.dumps(build_manifest(source, image_root, limit=2)))
    report = run_experiment(manifest, image_root, Captioner(), limit=2)
    reference.write_text(json.dumps(report))
    before = {p.name: sha256_file(p) for p in image_root.iterdir()}
    prepared = benchmark.prepare_workload(manifest, image_root, reference)
    assert len(prepared) == 4 and [p["image_id"] for p in prepared] == [1, 1, 2, 2]
    assert before == {p.name: sha256_file(p) for p in image_root.iterdir()}
    report["samples"][0]["conditions"]["original"]["pixel_sha256"] = "wrong"
    reference.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="pixels"):
        benchmark.prepare_workload(manifest, image_root, reference)
    report["manifest_sha256"] = "wrong"
    reference.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="identities"):
        benchmark.prepare_workload(manifest, image_root, reference)


def test_workstation_results_are_routed_and_not_called_vram():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    for path in ("projects/image_text_retrieval/README.md", "docs/08_llm_engineering/04_evaluation_benchmark.md"):
        assert "WORKSTATION_BASELINE.md" in (root / path).read_text()
    record = (root / "projects/image_text_retrieval/WORKSTATION_BASELINE.md").read_text()
    for phrase in ("60/60", "进程生命周期的峰值", "TTFT/TPOT 未测", "功耗未测",
                   "不说明之前的描述事实正确", "GPU 的性能上限"):
        assert phrase in record


def test_workstation_records_match_summary_and_frozen_task():
    from projects.prompt_comparison.workstation import summary
    from projects.prompt_comparison.main import DEFAULT_REPORT,digest
    r=json.loads((ROOT/'projects/prompt_comparison/workstation_results.json').read_text())
    assert r['reference_sha256']==digest(DEFAULT_REPORT)
    assert r['all_task_outputs_match_reference']
    for mode in ('zero_shot','few_shot'):
        rows=[x for x in r['records'] if x['mode']==mode]
        assert summary(rows)==r['summary'][mode]
        assert len(rows)==48 and len({x['id'] for x in rows})==16
        assert all(x['output_tokens']==7 for x in rows)
        assert all(0<x['ttft_seconds']<x['seconds'] for x in rows)
    assert {(x['input_tokens'],x['positions']) for x in r['controlled_forward']}=={(64,4),(64,16),(256,4),(256,16)}


def test_deployment_default_command_replays_audited_report(monkeypatch, capsys):
    from projects.prompt_comparison import workstation

    monkeypatch.setattr('sys.argv', ['workstation'])
    workstation.main()
    result = json.loads(capsys.readouterr().out)
    assert result['zero_shot']['unique_queries'] == 16
    assert result['few_shot']['calls'] == 48
