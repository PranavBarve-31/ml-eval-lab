"""Train a classical ML model, evaluate it, and log the run."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from ml_eval_lab.evaluate import evaluate_classifier
from ml_eval_lab.tracking import log_run


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0
    )

    params = {"n_estimators": 100, "max_depth": 4, "random_state": 0}
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = evaluate_classifier(y_test, y_pred)

    record = log_run("iris_random_forest", params, metrics)
    print("Metrics:", metrics)
    print("Logged run to:", record["timestamp"])


if __name__ == "__main__":
    main()
