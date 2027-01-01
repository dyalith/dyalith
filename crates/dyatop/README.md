# dyatop

`dyatop` is a pure-Rust live console monitor for the Dyalith inference engine.
It uses zero external crates, zero Python, and zero CUDA libraries.

## Features

- Live decode and prefill throughput, live prefill progress bar and ETA, token acceptance, jitter (`p50` and `p99`), and `TreeSpark` telemetry with Unicode 2x4 Braille waveforms.
- Live 4-GPU Volta utilization, VRAM usage, temperature, power draw, SM clock, and volatile uncorrected ECC status.
- Per-core physical CPU load grid (`43+1` core isolation layout) and RAM plus `Engram` memory usage from `/proc/stat` and `/proc/meminfo`.
- Live `/proc/<pid>/maps` and `/proc/<pid>/fd` verification of zero CUDA libraries and direct `/dev/nvidia*` file descriptors.
- Live `1M–10M` context slot fill bars (`FP4` / `TurboQuant`), `SeqMoE` GPU expert hit rate, `LRU` pool residency, `EFFORT` / `THINK` telemetry, and recent request stream.

## Build and Run

```bash
cargo build --release -p dyatop
./target/release/dyatop
```

## Options

- `--url URL`: Server endpoint (default: `http://127.0.0.1:8091`).
- `--config PATH`: Path to `config.json` for Bearer authentication.
- `--interval MS`: Poll interval in milliseconds (default: `500`).
- `--theme NAME`: Color theme (`classic`, `gruvbox`, or `mono`).
- `--once`: Render one snapshot and exit.
- `--size WxH`: Override terminal size for `--once`.
- `-V`, `--version`: Print version and exit.

## Keys

- `q` or `Ctrl-C`: Exit.
- `r`: Reset graph history.
- `g`: Change inference graph mode (`auto`, `pf`, `dec`).
- `t`: Change theme (`classic`, `gruvbox`, `mono`).
- `+` / `-`: Increase or decrease refresh rate.

## Scientific Foundations

The Dyalith engine uses verified scientific methods from global and Soviet computing research. See [`FOUNDATIONS.md`](../../FOUNDATIONS.md) for the ranked list of 47 primary works.

## License

Licensed under the **MIT + No Claude or OpenAI License (`MIT-NoClaude-OpenAI-1.0`)** (`SPDX-License-Identifier: LicenseRef-MIT-NoClaude-OpenAI-1.0`). See [`LICENSE`](../../LICENSE).
