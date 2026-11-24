import json
from dataclasses import asdict

import pytest

from eval import locked_score
from eval.stages import SystemSpec


@pytest.fixture
def locked_inputs(tmp_path, monkeypatch):
    clip = "sample"
    truth = tmp_path / "truth"
    truth.mkdir()
    (truth / "sample.json").write_text(
        json.dumps(
            {
                "clip": clip,
                "site": "site",
                "fps": 10,
                "size": [100, 100],
                "sample_period_s": 1,
                "shots": [{"id": "s1", "start": 0, "end": 10, "view": "fixed"}],
                "samples": [{"shot": "s1", "frame": 50, "t": 5}],
            }
        )
    )
    runs = tmp_path / "runs"
    folder = runs / "S2"
    folder.mkdir(parents=True)
    spec = SystemSpec(
        "S2", "S", "chd", 0.25, 4, missing_vest_means_not_wearing=True, gate_min_height=40
    )
    (folder / "meta.json").write_text(
        json.dumps({"types": spec.types(), "set": "test", "spec": asdict(spec)})
    )
    (folder / "sample.alerts.jsonl").touch()
    (folder / "sample.judgements.jsonl").write_text('{"t": 5, "people": []}\n')
    selected = {"sample": {"site": "site", "shots": ["s1"]}}
    monkeypatch.setattr(locked_score, "selection", lambda include_shake: selected)
    out = tmp_path / "report"
    args = ["--truth", str(truth), "--runs", str(runs), "--systems", "S2", "--out", str(out)]
    return args, truth, folder, out


def test_measured_empty_alert_log_can_be_scored(locked_inputs):
    args, truth, _, out = locked_inputs
    (truth / "irrelevant.json").write_text("invalid json")
    assert locked_score.main(args) == 0
    results = json.loads((out / "report.json").read_text())
    assert results["clips"] == ["sample"]
    assert results["primary"] == "S2"
    assert len(results["frozen_systems_sha256"]) == 64


def test_refuses_missing_predictions_and_truncated_judgements(locked_inputs, capsys):
    args, _, folder, out = locked_inputs
    (folder / "sample.alerts.jsonl").unlink()
    (folder / "sample.judgements.jsonl").write_text('{"t": 0, "people": []}\n')
    with pytest.raises(SystemExit) as error:
        locked_score.main(args)
    assert error.value.code == 1
    stderr = capsys.readouterr().err
    assert "sample.alerts.jsonl" in stderr
    assert "no replay frames near 1 truth samples" in stderr
    assert not out.exists()


def test_refuses_changed_run_and_missing_truth(locked_inputs, capsys):
    args, truth, folder, out = locked_inputs
    (truth / "sample.json").unlink()
    path = folder / "meta.json"
    meta = json.loads(path.read_text())
    meta["spec"]["required_flags"] = 2
    path.write_text(json.dumps(meta))
    with pytest.raises(SystemExit) as error:
        locked_score.main(args)
    assert error.value.code == 1
    stderr = capsys.readouterr().err
    assert "sample.json" in stderr
    assert "differs from the frozen system settings" in stderr
    assert not out.exists()


def test_rejects_alerts_from_a_different_clip(locked_inputs, capsys):
    args, _, folder, out = locked_inputs
    (folder / "sample.alerts.jsonl").write_text(
        json.dumps(
            {"clip": "other", "type": "in_restricted_zone", "confirmed_s": 5, "box": [1, 2, 3, 4]}
        )
        + "\n"
    )
    with pytest.raises(SystemExit) as error:
        locked_score.main(args)
    assert error.value.code == 1
    assert "alert clip, type or timestamp" in capsys.readouterr().err
    assert not out.exists()
