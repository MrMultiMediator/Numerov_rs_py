#!/usr/bin/env python3
"""Benchmark the Python and Rust Numerov solvers and plot their timing comparison."""

import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RUST_DIR = ROOT / "numerov"
RUST_MANIFEST = RUST_DIR / "Cargo.toml"
PYTHON_SCRIPT = ROOT / "numerov.py"
RANGES = ((0.0, 4.0), (0.0, 7.0), (0.0, 10.0))
REPETITIONS = 3
MONTE_CARLO_SAMPLES = 250
RNG_SEED = 20261127
TIMING_RE = re.compile(r"Solver total:\s*([0-9]+(?:\.[0-9]+)?)\s*s")


def solver_time(command, env):
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"Solver timed out after 120 seconds.\nCommand: {command}"
        ) from error
    match = TIMING_RE.search(result.stdout)
    if match is None:
        raise RuntimeError(
            "Solver timing was not found in output.\n"
            f"Command: {command}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return float(match.group(1))


def print_environment():
    print(f"Platform: {platform.platform()}")
    print(f"Machine: {platform.machine()}")
    print(f"Python: {platform.python_version()}")
    rustc = subprocess.run(
        ["rustc", "--version"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    print(f"{rustc.stdout.strip()}")
    print(f"NumPy: {np.__version__}")
    print(f"Matplotlib: {matplotlib.__version__}")
    return (
        f"{platform.platform()}; Python {platform.python_version()}; "
        f"{rustc.stdout.strip()}; NumPy {np.__version__}; "
        f"Matplotlib {matplotlib.__version__}"
    )


def update_readme(results, environment, slope_mean, slope_std):
    start_marker = "<!-- BENCHMARK RESULTS START -->"
    end_marker = "<!-- BENCHMARK RESULTS END -->"
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text()
    start = readme.index(start_marker) + len(start_marker)
    end = readme.index(end_marker, start)

    lines = [
        "",
        "",
        f"Environment: {environment}.",
        "",
        "| Energy range | Python mean +/- SD (s) | Rust mean +/- SD (s) |",
        "| --- | ---: | ---: |",
    ]
    for index, (lower, upper) in enumerate(RANGES):
        python_mean, python_std, rust_mean, rust_std = results[index]
        lines.append(
            f"| {lower:g}-{upper:g} | {python_mean:.6f} +/- {python_std:.6f} "
            f"| {rust_mean:.6f} +/- {rust_std:.6f} |"
        )
    lines.extend(
        [
            "",
            f"Estimated Rust speedup (Python runtime / Rust runtime): "
            f"**{slope_mean:.3f} +/- {slope_std:.3f}x** "
            f"(mean +/- sample SD; {MONTE_CARLO_SAMPLES} draws).",
            "",
            "![Python versus Rust solver timings](benchmark_results.png)",
            "",
        ]
    )
    readme_path.write_text(readme[:start] + "\n".join(lines) + readme[end:])


def main():
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[variable] = "1"

    environment = print_environment()
    python_command = [sys.executable, str(PYTHON_SCRIPT)]
    rust_command = [
        "cargo",
        "run",
        "--release",
        "--quiet",
        "--manifest-path",
        str(RUST_MANIFEST),
        "--",
    ]
    commands = {"Python": python_command, "Rust": rust_command}

    # Warm both implementations once; warm-up runs are excluded from the results.
    for implementation, command in commands.items():
        print(f"Warming {implementation}...")
        solver_time(command + ["0", "7"], env)
        print(f"{implementation} warm-up complete.")

    order_rng = np.random.default_rng(RNG_SEED)
    samples = {
        implementation: np.empty((len(RANGES), REPETITIONS), dtype=float)
        for implementation in commands
    }

    for range_index, (lower, upper) in enumerate(RANGES):
        for repetition in range(REPETITIONS):
            order = order_rng.permutation(tuple(commands))
            for implementation in order:
                print(
                    f"Running {implementation}: "
                    f"range {lower:g}-{upper:g}, repetition {repetition + 1}",
                    flush=True,
                )
                samples[implementation][range_index, repetition] = solver_time(
                    commands[implementation] + [str(lower), str(upper)], env
                )

    python_means = samples["Python"].mean(axis=1)
    python_stds = samples["Python"].std(axis=1, ddof=1)
    rust_means = samples["Rust"].mean(axis=1)
    rust_stds = samples["Rust"].std(axis=1, ddof=1)

    monte_carlo_rng = np.random.default_rng(RNG_SEED + 1)
    rust_draws = monte_carlo_rng.normal(
        rust_means, rust_stds, size=(MONTE_CARLO_SAMPLES, len(RANGES))
    )
    python_draws = monte_carlo_rng.normal(
        python_means, python_stds, size=(MONTE_CARLO_SAMPLES, len(RANGES))
    )
    if np.any(rust_draws <= 0.0) or np.any(python_draws <= 0.0):
        raise ValueError(
            "Gaussian timing samples included nonpositive values; "
            "the normal approximation is unsuitable for these measurements."
        )

    slopes = np.sum(rust_draws * python_draws, axis=1) / np.sum(
        rust_draws**2, axis=1
    )
    slope_mean = slopes.mean()
    slope_std = slopes.std(ddof=1)

    print("\nSolver time (seconds; mean +/- sample standard deviation, n=3)")
    print("Range     Python               Rust")
    for index, (lower, upper) in enumerate(RANGES):
        print(
            f"{lower:g}-{upper:g}     "
            f"{python_means[index]:.6f} +/- {python_stds[index]:.6f}     "
            f"{rust_means[index]:.6f} +/- {rust_stds[index]:.6f}"
        )
    print(
        f"\nEstimated Rust speedup (Python runtime / Rust runtime): "
        f"{slope_mean:.3f} +/- {slope_std:.3f}x "
        f"(mean +/- sample SD, {MONTE_CARLO_SAMPLES} draws)"
    )

    results = [
        (python_means[i], python_stds[i], rust_means[i], rust_stds[i])
        for i in range(len(RANGES))
    ]

    fig, ax = plt.subplots(figsize=(7, 5))
    for index, (lower, upper) in enumerate(RANGES):
        ax.errorbar(
            rust_means[index],
            python_means[index],
            xerr=rust_stds[index],
            yerr=python_stds[index],
            fmt="o",
            capsize=4,
        )
        ax.annotate(
            f"{lower:g}-{upper:g}",
            (rust_means[index], python_means[index]),
            xytext=(6, 6),
            textcoords="offset points",
        )

    x_limit = max(rust_means + rust_stds) * 1.05
    x_line = np.linspace(0.0, x_limit, 200)
    ax.plot(x_line, slope_mean * x_line, label="Mean speedup fit")
    ax.fill_between(
        x_line,
        np.maximum(0.0, (slope_mean - slope_std) * x_line),
        (slope_mean + slope_std) * x_line,
        alpha=0.2,
        label="Speedup +/- 1 SD",
    )
    ax.plot(x_line, x_line, "--", color="gray", label="Equal runtime")
    ax.set(
        xlabel="Rust solver time (s)",
        ylabel="Python solver time (s)",
        title=f"Rust is {slope_mean:.2f} +/- {slope_std:.2f}x faster",
        xlim=(0.0, x_limit),
        ylim=(0.0, max(python_means + python_stds) * 1.05),
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plot_path = ROOT / "benchmark_results.png"
    fig.savefig(plot_path, dpi=160)
    update_readme(results, environment, slope_mean, slope_std)
    print(f"Plot written to {plot_path}")


if __name__ == "__main__":
    main()
