# Numerov 1D Eigensolver

An implementation of the Numerov 1D eigensolver in Rust and Python. The Rust implementation runs approx. 100x faster. Pass an energy range to find all eigenvalues and eigenfunctions within it.

The implementation was inspired in part by the Numerov method presented in Ira Levine's *Quantum Chemistry*.

## Python

```sh
conda env create -f environment.yml
python numerov.py lower_E upper_E
```

## Rust

```sh
cd numerov
cargo run --release -- lower_E upper_E
```

## Benchmark methodology and results

Run `python benchmark.py` from the repository root. The script invokes the Rust
implementation with `cargo run --release`, performs one untimed warm-up per
implementation, and then runs each energy range three times in randomized
implementation order. It records solver-internal total time, including the
initial scan and refinement, but excluding process startup, Python imports and
setup, and final wavefunction generation and plotting. Each implementation
runs as one process; common numerical-library thread settings are capped at
one. The process is not pinned to a particular CPU core.

The plot puts Rust runtime on the x-axis and Python runtime on the y-axis, with
sample-standard-deviation error bars. The speedup is the multiplier
Python-runtime / Rust-runtime: for example, 10x means Python takes 10 times as
long, or Rust is 10 times faster. The estimate is an origin-constrained
least-squares slope. Its uncertainty is estimated using 250 seeded Monte Carlo
draws: each runtime is sampled independently from a Gaussian with that range's
measured mean and sample standard deviation, and a slope is fit through the
origin. This is exploratory, not a confidence interval.
Triplicate measurements give a weak estimate of run-to-run variation, and
Monte Carlo draws do not replace additional benchmark runs.

### Latest benchmark results

Run `python benchmark.py` to populate this table and generate the plot.
<!-- BENCHMARK RESULTS START -->

Environment: Linux-6.17.0-20-generic-x86_64-with-glibc2.39; Python 3.13.18; rustc 1.100.1 (20ddd0171 2026-11-25); NumPy 2.5.4; Matplotlib 3.11.2.

| Energy range | Python mean +/- SD (s) | Rust mean +/- SD (s) |
| --- | ---: | ---: |
| 0-4 | 1.650487 +/- 0.025441 | 0.016718 +/- 0.000242 |
| 0-7 | 3.611893 +/- 0.086674 | 0.039125 +/- 0.000251 |
| 0-10 | 5.358808 +/- 0.184333 | 0.057957 +/- 0.000122 |

Estimated Rust speedup (Python runtime / Rust runtime): **92.638 +/- 1.908x** (mean +/- sample SD; 250 Monte Carlo draws).

![Python versus Rust solver timings](benchmark_results.png)

<!-- BENCHMARK RESULTS END -->
