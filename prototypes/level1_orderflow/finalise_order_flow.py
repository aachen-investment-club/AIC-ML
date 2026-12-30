"""Finish the existing Level 1 notebook: %run -i finalise_order_flow.py

Run after Section 6 has created the chronological, scaled train/val/test arrays.
The original notebook models and training histories are left intact.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def _show(table):
    try:
        from IPython.display import display
    except ImportError:
        print(table.to_string())
    else:
        display(table)


def _linear_inputs(inputs):
    return np.column_stack([np.ones(len(inputs)), inputs.reshape(len(inputs), -1)])


def _scores(actual, predictions):
    actual = np.asarray(actual, dtype=float).reshape(-1)
    rows = []
    for name, predicted in predictions.items():
        predicted = np.asarray(predicted, dtype=float).reshape(-1)
        if predicted.shape != actual.shape or not np.isfinite(predicted).all():
            raise ValueError(f"Invalid or misaligned predictions for {name}.")
        errors = predicted - actual
        rows.append({"Predictor": name,
                     "MSE (bps^2)": float(np.mean(errors ** 2)),
                     "MAE (bps)": float(np.mean(np.abs(errors)))})
    return pd.DataFrame(rows).set_index("Predictor")


def _fit_networks(inputs, targets, units, max_epochs, batch_size, seed):
    import tensorflow as tf

    models, histories = {}, {}
    for name in ("LSTM", "CNN-LSTM"):
        tf.keras.utils.set_random_seed(seed)
        layers = [tf.keras.layers.Input(shape=inputs["Training"].shape[1:])]
        if name == "CNN-LSTM":
            layers.append(tf.keras.layers.Conv1D(
                filters=8, kernel_size=2, padding="valid", activation="relu"))
        layers.extend([tf.keras.layers.LSTM(units), tf.keras.layers.Dense(1)])
        model = tf.keras.Sequential(layers)
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=3,
            min_delta=0, restore_best_weights=True, verbose=1)
        print(f"\nTraining a fresh {name}: at most {max_epochs} epochs.")
        history = model.fit(
            inputs["Training"], targets["Training"],
            validation_data=(inputs["Validation"], targets["Validation"]),
            epochs=max_epochs, batch_size=batch_size, shuffle=False,
            callbacks=[early_stop], verbose=1)
        models[name] = model
        histories[name] = {key: [float(value) for value in values]
                           for key, values in history.history.items()}
    return models, histories, tf.__version__


def _markdown_table(table):
    columns = [str(table.index.name or "Predictor")] + list(table.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for name, row in table.iterrows():
        lines.append("| " + str(name) + " | " +
                     " | ".join(f"{float(value):.6f}" for value in row) + " |")
    return "\n".join(lines)


def finish_order_flow(namespace, output_root="artifacts"):
    """Use existing prepared arrays; select by validation before testing."""
    required = ("X_train_scaled", "X_val_scaled", "X_test_scaled",
                "y_train", "y_val", "y_test", "feature_mean", "feature_std")
    missing = [key for key in required if key not in namespace]
    if missing:
        raise RuntimeError("Run notebook Sections 1–6 first. Missing: " +
                           ", ".join(missing))

    inputs = {label: np.asarray(namespace[f"X_{part}_scaled"], dtype=np.float32)
              for label, part in (("Training", "train"),
                                  ("Validation", "val"), ("Test", "test"))}
    # Original y_train/y_val/y_test are fractional returns, not basis points.
    targets = {label: np.asarray(namespace[f"y_{part}"], dtype=np.float32).reshape(-1)
                     * 10_000
               for label, part in (("Training", "train"),
                                   ("Validation", "val"), ("Test", "test"))}
    shape = inputs["Training"].shape[1:]
    if len(shape) != 2 or shape[0] < 2 or shape[1] != 2:
        raise ValueError("Expected windows of at least two updates with bOF/aOF.")
    for label in inputs:
        x, y = inputs[label], targets[label]
        if (x.ndim != 3 or x.shape[1:] != shape or not len(x)
                or len(x) != len(y) or not np.isfinite(x).all()
                or not np.isfinite(y).all()):
            raise ValueError(f"Invalid or misaligned {label.lower()} arrays.")
    mean = np.asarray(namespace["feature_mean"])
    std = np.asarray(namespace["feature_std"])
    if (mean.shape != (2,) or std.shape != (2,)
            or not np.isfinite(mean).all() or not np.isfinite(std).all()
            or np.any(std <= 0)):
        raise ValueError("Expected two finite training means and positive standard deviations.")
    # Catch stale scaled arrays if their unscaled counterparts are available.
    for label, part in (("Training", "train"), ("Validation", "val"), ("Test", "test")):
        if f"X_{part}" in namespace:
            expected = (np.asarray(namespace[f"X_{part}"]) - mean) / std
            if expected.shape != inputs[label].shape or not np.allclose(
                    expected, inputs[label], rtol=1e-5, atol=1e-6):
                raise ValueError("Scaling is stale. Rerun Section 6 before finishing.")

    units = int(namespace.get("LSTM_UNITS", 16))
    max_epochs = int(namespace.get("EPOCHS", 20))
    batch_size = int(namespace.get("BATCH_SIZE", 16))
    seed = int(namespace.get("RANDOM_SEED", 42))
    models, histories, tf_version = _fit_networks(
        inputs, targets, units, max_epochs, batch_size, seed)
    training_mean = float(targets["Training"].mean())
    linear_weights = np.linalg.lstsq(
        _linear_inputs(inputs["Training"]), targets["Training"], rcond=None)[0]

    def predictions(x):
        result = {"Predict zero": np.zeros(len(x)),
                  "Training mean": np.full(len(x), training_mean),
                  "Linear regression": _linear_inputs(x) @ linear_weights}
        result.update({name: model.predict(x, verbose=0).reshape(-1)
                       for name, model in models.items()})
        return result

    training = _scores(targets["Training"], predictions(inputs["Training"]))
    validation = _scores(targets["Validation"], predictions(inputs["Validation"]))
    for name in models:
        best_logged = min(histories[name]["val_loss"])
        if not np.isclose(best_logged, validation.loc[name, "MSE (bps^2)"],
                          rtol=1e-4, atol=1e-7):
            raise RuntimeError(f"{name} does not match its best validation epoch.")

    print("\nTraining diagnostic and validation results:")
    _show(pd.concat({"Training": training, "Validation": validation}, axis=1))
    # Freeze this choice BEFORE evaluating any test predictions or test errors.
    selected = str(validation["MSE (bps^2)"].idxmin())
    print(f"\nPredictor selected using VALIDATION MSE: {selected}")
    print("Final evaluation on the later chronological test split:")
    test_predictions = predictions(inputs["Test"])
    test = _scores(targets["Test"], test_predictions)
    _show(test)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = Path(output_root) / f"order_flow_{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    for label, table in (("training", training), ("validation", validation), ("test", test)):
        table.to_csv(directory / f"{label}_scores.csv")
    pd.DataFrame({"actual_bps": targets["Test"], **test_predictions}).to_csv(
        directory / "test_predictions.csv", index=False)
    for name, model in models.items():
        model.save(str(directory / ("lstm.keras" if name == "LSTM" else "cnn_lstm.keras")))
    np.savez(directory / "preprocessing_and_linear.npz",
             feature_mean=mean, feature_std=std, linear_weights=linear_weights,
             training_mean_bps=training_mean,
             features=np.array(["bOF", "aOF"]), history_length=shape[0],
             target_multiplier=10_000)
    (directory / "training_histories.json").write_text(
        json.dumps(histories, indent=2, allow_nan=False), encoding="utf-8")

    metadata = {
        "instrument": str(namespace.get("INSTRUMENT", "AAPL.O")),
        "start": str(namespace.get("START", "not recorded")),
        "end": str(namespace.get("END", "not recorded")),
        "book_levels": 1, "features": ["bOF", "aOF"],
        "history_length": int(shape[0]), "prediction_units": "bps",
        "target": "Immediately next quote event's fractional mid-price return times 10000",
        "examples": {label: len(x) for label, x in inputs.items()},
        "seed": seed, "max_epochs": max_epochs, "batch_size": batch_size,
        "lstm_units": units, "cnn_filters": 8, "cnn_kernel_size": 2,
        "optimizer": "adam", "loss": "mse", "early_stopping_patience": 3,
        "restore_best_weights": True, "shuffle": False,
        "selection_metric": "Validation MSE (bps^2)", "selected_predictor": selected,
        "best_epoch": {name: int(np.argmin(h["val_loss"]) + 1)
                       for name, h in histories.items()},
        "tensorflow_version": tf_version, "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    for key, source in (("raw_events", "df_larger"), ("quote_rows", "quotes_prepared")):
        if source in namespace:
            metadata[key] = len(namespace[source])
    for key in ("TRAIN_CUTOFF_FRACTION", "VALIDATION_CUTOFF_FRACTION"):
        if key in namespace:
            metadata[key.lower()] = float(namespace[key])
    (directory / "run_config.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")

    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, (name, history) in zip(axes, histories.items()):
        epochs = np.arange(1, len(history["loss"]) + 1)
        axis.plot(epochs, history["loss"], label="Training MSE")
        axis.plot(epochs, history["val_loss"], label="Validation MSE")
        axis.axhline(validation.loc["Predict zero", "MSE (bps^2)"],
                     color="gray", linestyle="--", label="Zero validation MSE")
        best = metadata["best_epoch"][name]
        axis.scatter(best, history["val_loss"][best - 1], color="black",
                     zorder=3, label="Restored epoch")
        axis.set(title=name, xlabel="Epoch", ylabel="MSE (bps²)")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(directory / "learning_curves.png", dpi=160)
    plt.show()
    plt.close(figure)

    zero = test.loc["Predict zero", "MSE (bps^2)"]
    chosen = test.loc[selected, "MSE (bps^2)"]
    comparison = (f"Test MSE improvement over zero: {100 * (zero - chosen) / zero:.2f}%."
                  if zero > 0 else "Zero test MSE is zero; a relative improvement is undefined.")
    summary = (
        "# Level 1 order-flow forecasting prototype\n\n"
        f"Instrument: {metadata['instrument']}. Requested sample: "
        f"{metadata['start']} to {metadata['end']}.\n\n"
        "The inputs contain bid and ask order flow from one book level. Each "
        f"window has {shape[0]} updates and two features. The target is the "
        "immediately next quote event's mid-price return in basis points. "
        "Invalid quotes remain as gaps; input windows require complete valid flows. "
        "The chronological split and training-only scaling come from notebook Section 6.\n\n"
        "Both neural networks were trained afresh with Adam, MSE, and validation "
        "early stopping. We restored the epoch with the lowest validation MSE. "
        "The two constant baselines and linear regression were fitted using training "
        "targets only. The predictor was selected using validation MSE before test scoring.\n\n"
        "## Validation results\n\n" + _markdown_table(validation) + "\n\n"
        "## Later test results\n\n" + _markdown_table(test) + "\n\n"
        f"The validation-selected predictor was {selected}. Its test MSE was "
        f"{chosen:.6f} bps². {comparison} The test table is a final comparison, "
        "not a source for further tuning or retrospective model selection.\n\n"
        "## Scope and limitations\n\n"
        "This is a research prototype based on a short, single-instrument sample. "
        "A larger multi-session evaluation is future work. The exact feed meaning "
        "of explicit zero quotes and the size units still need confirmation. "
        "These are prediction-error measurements; transaction costs, execution, "
        "and trading profitability were not evaluated.\n\n"
        "## Saved files\n\n"
        "Both neural networks are saved as .keras files. Training/validation/test "
        "scores, test predictions, configuration, training histories, learning curves, "
        "and training scaling statistics are saved alongside this report. "
        "The NPZ also contains the linear coefficients and training mean. "
        "The first linear coefficient is the intercept. To reuse a neural network, "
        "first compute the same order-flow windows and apply the saved training "
        "mean and standard deviation. Network outputs are already in basis points.\n"
    )
    (directory / "PROJECT_SUMMARY.md").write_text(summary, encoding="utf-8")
    print(f"\nFinished. Saved models, results, configuration and report to:\n{directory.resolve()}")
    print("Keep this run fixed when writing your conclusions.")
    return {"directory": directory.resolve(), "selected_predictor": selected,
            "training": training, "validation": validation, "test": test,
            "models": models, "histories": histories}


if __name__ == "__main__":
    final_results = finish_order_flow(globals())
