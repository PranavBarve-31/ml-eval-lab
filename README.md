# ml-eval-lab

A scaffold for testing and improving ML models: an evaluation harness for
classical ML (scikit-learn) and deep learning (PyTorch) models, plus
experiment tracking (MLflow, with a zero-dependency local JSON log as a
fallback/companion).

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Layout

- `src/ml_eval_lab/evaluate.py` — metric functions for classifiers and regressors
- `src/ml_eval_lab/tracking.py` — `log_run(experiment, params, metrics)` logs to
  `runs/<experiment>/*.json` and to MLflow if installed; `load_runs(experiment)`
  reads the local log back
- `examples/sklearn_classifier_example.py` — RandomForest on Iris
- `examples/pytorch_regressor_example.py` — small MLP on synthetic regression data
- `tests/` — pytest tests for the harness itself

## Usage

Run an example end to end (trains a model, evaluates it, logs the run):

```
python examples/sklearn_classifier_example.py
python examples/pytorch_regressor_example.py
```

Browse logged runs with the MLflow UI:

```
mlflow ui
```

Run the test suite:

```
pytest
```
