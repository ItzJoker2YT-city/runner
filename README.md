# Runner

A tiny GPT-style language model written from scratch in **pure Rust** (zero external crates).

- **984,192 parameters** (~1M)
- **100,000-token context window**
- Byte-level tokenizer (vocab 256) — any UTF-8 text works
- Hand-written forward **and** backward passes (no autograd), verified with finite-difference gradient checks
- AdamW optimizer with gradient clipping, linear warmup + cosine LR decay
- Binary checkpoint format (`runner.bin`)

## Architecture

Pre-norm decoder-only transformer:

```
token embedding (256 x 128)
4 x [ RMSNorm -> causal multi-head self-attention (RoPE) -> residual
      RMSNorm -> GELU MLP (128 -> 640 -> 128) -> residual ]
RMSNorm -> linear head (128 -> 256)
```

| Setting | Value |
|---|---|
| vocab | 256 |
| d_model | 128 |
| layers | 4 |
| heads | 4 (head_dim 32) |
| d_ff | 640 |
| context | 100,000 tokens |
| RoPE base | 1,000,000 |

Attention is computed row-by-row, so memory is O(T·d) instead of O(T²).
Generation uses an incremental KV cache. `--window N` enables sliding-window
attention to bound per-token cost at very long contexts.

## Build

```sh
cargo build --release
cargo test --release      # includes the gradient check
```

## Usage

```sh
# Show model configuration
./target/release/runner info

# Train (byte-level, random contiguous chunks)
./target/release/runner train --data data/sample.txt \
    --steps 500 --seq 128 --batch 1 --lr 3e-3 --out runner.bin

# Generate
./target/release/runner generate --model runner.bin \
    --prompt "Runner is" --tokens 200 --temp 0.8
```

### Training flags

| Flag | Default | Meaning |
|---|---|---|
| `--data` | required | training text file |
| `--steps` | 500 | optimizer steps |
| `--seq` | 128 | tokens per chunk |
| `--batch` | 1 | gradient accumulation chunks per step |
| `--lr` | 3e-3 | peak learning rate (warmup + cosine decay) |
| `--wd` | 0.01 | decoupled weight decay |
| `--clip` | 1.0 | global gradient-norm clip |
| `--window` | 0 | sliding-window size (0 = full causal) |
| `--max-seq` | 100000 | context window stored in the checkpoint |
| `--seed` | 1337 | RNG seed |
| `--out` | runner.bin | checkpoint path |
| `--log-every` | 10 | log interval |
| `--save-every` | 0 | write the checkpoint every N steps (0 = only at the end) |
| `--init` | none | resume weights from an existing checkpoint |

### Generation flags

| Flag | Default | Meaning |
|---|---|---|
| `--model` | required | checkpoint path |
| `--prompt` | "" | prompt text |
| `--tokens` | 200 | tokens to generate |
| `--temp` | 0.8 | sampling temperature (0 = greedy) |
| `--seed` | 7 | RNG seed |

### Environment

- `RUNNER_THREADS=N` — number of matmul threads (default 1; thread spawn cost
  dominates for these small matrices, so single-threaded is fastest).

## Files

| File | Purpose |
|---|---|
| `src/ops.rs` | dense matmul + backward kernels (optional threading) |
| `src/model.rs` | config, params, forward, KV-cache decode, backward, tests |
| `src/optim.rs` | AdamW + gradient clipping |
| `src/tokenizer.rs` | byte-level encode/decode |
| `src/data.rs` | random contiguous chunk sampler |
| `src/serialize.rs` | binary checkpoint save/load |
| `src/util.rs` | xorshift RNG, flag parsing |
| `src/main.rs` | CLI: info / train / generate |
