# Inference benchmark teardown

## What it is

Compare vLLM, SGLang, and TensorRT-LLM on latency, throughput, and cost.

## How to run

Preview the report from the repo root. Use a fresh output directory.

```sh
cargo run --release -- demo ./results/fixture
```

Open `results/fixture/REPORT.md` or `results/fixture/pareto.svg`. The demo uses synthetic data.

## Other things

[Live runs, metrics, and tests](docs/reference.md)
