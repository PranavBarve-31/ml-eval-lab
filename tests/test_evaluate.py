import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_eval_lab.evaluate import evaluate_classifier, evaluate_regressor


def test_evaluate_classifier_perfect():
    metrics = evaluate_classifier([0, 1, 1, 0], [0, 1, 1, 0])
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0


def test_evaluate_classifier_imperfect():
    metrics = evaluate_classifier([0, 1, 1, 0], [0, 1, 0, 0])
    assert 0.0 <= metrics["accuracy"] < 1.0


def test_evaluate_regressor_perfect():
    metrics = evaluate_regressor([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert metrics["mse"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["r2"] == 1.0
