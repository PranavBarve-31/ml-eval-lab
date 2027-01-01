"""Experiment tracking: logs every run to local JSON files and, if mlflow
is installed, to MLflow as well. The JSON log has no dependencies and is
always written, so you never lose a run just because MLflow isn't set up.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def log_run(experiment_name, params, metrics, tags=None):
    """Record one run's params and metrics. Returns the run record dict."""
    record = {
        "experiment": experiment_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "params": params,
        "metrics": metrics,
        "tags": tags or {},
    }

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    exp_dir = RUNS_DIR / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    run_file = exp_dir / f"{record['timestamp'].replace(':', '-')}.json"
    run_file.write_text(json.dumps(record, indent=2))

    try:
        import mlflow

        mlflow.set_experiment(experiment_name)
        with mlflow.start_run():
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            if tags:
                mlflow.set_tags(tags)
    except ImportError:
        pass

    return record


def load_runs(experiment_name):
    """Load all logged runs for an experiment from the local JSON log."""
    exp_dir = RUNS_DIR / experiment_name
    if not exp_dir.exists():
        return []
    return [json.loads(f.read_text()) for f in sorted(exp_dir.glob("*.json"))]
