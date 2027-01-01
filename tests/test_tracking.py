import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_eval_lab import tracking


def test_log_and_load_run(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "RUNS_DIR", tmp_path)

    record = tracking.log_run(
        "unit_test_experiment",
        params={"lr": 0.01},
        metrics={"accuracy": 0.9},
    )
    assert record["experiment"] == "unit_test_experiment"

    runs = tracking.load_runs("unit_test_experiment")
    assert len(runs) == 1
    assert runs[0]["metrics"]["accuracy"] == 0.9


def test_load_runs_missing_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "RUNS_DIR", tmp_path)
    assert tracking.load_runs("does_not_exist") == []
