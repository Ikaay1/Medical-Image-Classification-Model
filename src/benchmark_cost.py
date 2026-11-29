"""Measure what each uncertainty method costs to run (final report).

Usage:
    python -m src.benchmark_cost

Earlier reports described cost only by counting passes: one for softmax and
temperature scaling, 30 for MC Dropout, five for the ensemble. This script
measures it. Every method is timed on the same 4,680 held-out clean test
images, using the same prediction calls the evaluation scripts use, so the
numbers reflect how the results in this project were actually produced.

Each method is run once to warm up (the first Metal call compiles kernels and
would otherwise be charged to whichever method happens to go first), then
timed REPEATS times; the median is reported. Wall-clock time on a laptop is
noisy, so the ratios between methods matter more than the absolute numbers.

Training cost and storage are read from what is already on disk: each
member's recorded training time and the size of its saved model file.

Outputs:
    outputs/metrics/method_cost.json
"""

from __future__ import annotations

import json
import platform
import time

import numpy as np
from tensorflow import keras

from . import config, data, uncertainty as U
from .calibrate_severity import calibration_indices
from .evaluate_ensemble import combine

REPEATS = 3

# Two members' recorded training times include hours the laptop spent asleep
# (see the Weeks 10-12 report), so they say nothing about the method's cost.
# Only runs that went through without interruption are used for the estimate.
INTERRUPTED_RUNS = {"ensemble_seed44", "ensemble_seed45"}


def timed(fn, repeats: int = REPEATS) -> tuple[float, list[float]]:
    fn()  # warm-up, not timed
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times)), times


def main() -> None:
    images_u8, labels = data.load_split("test")
    heldout = np.ones(len(labels), dtype=bool)
    heldout[calibration_indices(len(labels))] = False
    images = images_u8[heldout].astype(np.float32) / 255.0
    n = len(images)
    print(f"Timing on {n} held-out clean test images, median of {REPEATS} runs\n")

    temperature = json.loads(config.TEMPERATURE_PATH.read_text())["temperature"]
    members = list(config.ENSEMBLE_MEMBERS)
    models = {m: keras.models.load_model(config.MODEL_DIR / f"{m}.keras") for m in members}
    base = models[config.BASELINE_MODEL_NAME]
    mc_model = U.build_mc_dropout_model(base)

    def run_softmax():
        U.softmax_probs(base.predict(images, batch_size=config.BATCH_SIZE, verbose=0))

    def run_temperature():
        U.temperature_probs(base.predict(images, batch_size=config.BATCH_SIZE, verbose=0),
                            temperature)

    def run_mc_dropout():
        U.mc_dropout_predict(mc_model, images)

    def run_ensemble():
        combine([models[m].predict(images, batch_size=config.BATCH_SIZE, verbose=0)
                 for m in members])

    plan = {
        "softmax": (run_softmax, 1, 1),
        "temperature": (run_temperature, 1, 1),
        "mc_dropout": (run_mc_dropout, 1, config.MC_DROPOUT_SAMPLES),
        "ensemble": (run_ensemble, len(members), len(members)),
    }

    # Training and storage, from files already on disk.
    train_minutes, sizes_mb = {}, {}
    for m in members:
        hist = json.loads((config.METRIC_DIR / f"{m}_history.json").read_text())
        train_minutes[m] = hist["training_seconds"] / 60
        sizes_mb[m] = (config.MODEL_DIR / f"{m}.keras").stat().st_size / 1e6
    clean_runs = [v for m, v in train_minutes.items() if m not in INTERRUPTED_RUNS]
    per_model_train = float(np.mean(clean_runs))
    per_model_mb = float(np.mean(list(sizes_mb.values())))

    results = {}
    for method, (fn, n_models, passes) in plan.items():
        seconds, all_times = timed(fn)
        results[method] = {
            "trained_models": n_models,
            "forward_passes_per_image": passes,
            "seconds_for_heldout_set": seconds,
            "all_runs_seconds": all_times,
            "ms_per_image": 1000 * seconds / n,
            "storage_mb": per_model_mb * n_models,
            "training_minutes_estimate": per_model_train * n_models,
        }
    ref = results["softmax"]["seconds_for_heldout_set"]
    for r in results.values():
        r["time_relative_to_softmax"] = r["seconds_for_heldout_set"] / ref

    print(f"{'method':<12s} {'models':>6s} {'passes':>6s} {'sec':>8s} "
          f"{'ms/img':>7s} {'x soft':>7s} {'MB':>6s} {'train min':>9s}")
    for method, r in results.items():
        print(f"{method:<12s} {r['trained_models']:>6d} {r['forward_passes_per_image']:>6d} "
              f"{r['seconds_for_heldout_set']:>8.2f} {r['ms_per_image']:>7.3f} "
              f"{r['time_relative_to_softmax']:>7.1f} {r['storage_mb']:>6.1f} "
              f"{r['training_minutes_estimate']:>9.0f}")

    out = config.METRIC_DIR / "method_cost.json"
    out.write_text(json.dumps({
        "n_images": n,
        "repeats": REPEATS,
        "batch_size": config.BATCH_SIZE,
        "machine": f"{platform.machine()} {platform.platform()}",
        "recorded_training_minutes": train_minutes,
        "interrupted_runs_excluded": sorted(INTERRUPTED_RUNS),
        "training_minutes_per_model": per_model_train,
        "model_file_mb": sizes_mb,
        "results": results,
    }, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
