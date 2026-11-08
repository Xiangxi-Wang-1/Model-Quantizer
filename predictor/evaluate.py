"""MAE and percentage MAPE; undefined MAPE at zero targets is omitted."""

import numpy as np
import pandas as pd


def metrics(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Expected nonempty, aligned observations")
    if not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
        raise ValueError("Metrics require finite observations")
    nonzero = actual != 0
    return {
        "MAE": float(np.mean(np.abs(actual - predicted))),
        "MAPE_pct": float(
            np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100
        )
        if nonzero.any()
        else None,
        "n": actual.size,
        "mape_n": int(nonzero.sum()),
    }


def comparison_table(records: list[dict]) -> str:
    return pd.DataFrame(records).to_string(index=False) if records else "No eligible targets."


def main():
    from predictor.train import main as train_main

    train_main()


if __name__ == "__main__":
    main()
