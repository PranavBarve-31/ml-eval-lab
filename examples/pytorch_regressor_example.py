"""Train a small PyTorch regression model, evaluate it, and log the run."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from torch import nn

from ml_eval_lab.evaluate import evaluate_regressor
from ml_eval_lab.tracking import log_run


class TinyMLP(nn.Module):
    def __init__(self, n_features, hidden_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main():
    X, y = make_regression(n_samples=500, n_features=10, noise=8.0, random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0
    )

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    params = {"hidden_size": 32, "lr": 0.01, "epochs": 200}
    model = TinyMLP(n_features=X.shape[1], hidden_size=params["hidden_size"])
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(params["epochs"]):
        optimizer.zero_grad()
        loss = loss_fn(model(X_train_t), y_train_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_t).numpy()

    metrics = evaluate_regressor(y_test, y_pred)

    record = log_run("regression_mlp", params, metrics)
    print("Metrics:", metrics)
    print("Logged run to:", record["timestamp"])


if __name__ == "__main__":
    main()
