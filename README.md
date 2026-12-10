# Inference benchmark teardown

## What it is

A Rust client measures streaming latency, token throughput, and cost for vLLM, SGLang, and TensorRT-LLM.

## How to run

Generate a sample report with synthetic data from the repo root. Use a fresh output directory.

```sh
cargo run --release -- demo ./results/fixture
```

Open `results/fixture/REPORT.md` or `results/fixture/pareto.svg`.

## Reference

[Live runs, metrics, and tests](docs/reference.md)
