//! Runner CLI: info / train / generate.

mod data;
mod model;
mod ops;
mod optim;
mod serialize;
mod tokenizer;
mod util;

use data::Dataset;
use model::{Config, Params};
use optim::AdamW;
use std::path::Path;
use std::time::Instant;
use tokenizer::Bpe;
use util::{flag, flag_f32, flag_u64, flag_usize, Rng};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    match cmd {
        "info" => cmd_info(),
        "train" => cmd_train(&args[2..]),
        "generate" => cmd_generate(&args[2..]),
        "bpe-debug" => cmd_bpe_debug(&args[2..]),
        "stats" => cmd_stats(&args[2..]),
        "help" | "--help" | "-h" => print_help(),
        other => {
            eprintln!("unknown command: {other}");
            print_help();
            std::process::exit(1);
        }
    }
}

fn print_help() {
    println!(
        r#"Runner — a tiny GPT-style language model in pure Rust

USAGE:
  runner info
  runner train    --data <file> [--steps 500] [--seq 128] [--lr 3e-3]
                  [--batch 1] [--seed 1337] [--out runner.bin]
                  [--window 0] [--max-seq 100000] [--log-every 10]
                  [--wd 0.01] [--clip 1.0] [--save-every 0]
                  [--init <checkpoint>] [--rope-base 1000000]
                  [--bpe <file>] [--bpe-out <file>]
  runner generate --model <file> --prompt "text" [--tokens 200]
                  [--temp 0.8] [--seed 7] [--bpe <file>]
  runner bpe-debug --bpe <file> [--text "text"]
  runner stats    --data <file> --bpe <file>

NOTES:
  * Without --bpe, training uses a byte-level tokenizer (vocab 256).
  * With --bpe <file>, a BPE tokenizer is used (learned or loaded).
  * --bpe-out <file> saves the learned BPE tokenizer to a file.
  * Default model: Runner-1M, 984,192 parameters, 100,000-token context window.
  * --window N enables sliding-window attention (0 = full causal attention).
"#
    );
}

fn cmd_bpe_debug(args: &[String]) {
    let bpe_path = flag(args, "--bpe").unwrap_or_else(|| {
        eprintln!("--bpe <file> is required");
        std::process::exit(1);
    });
    let text = flag(args, "--text").unwrap_or_else(|| "the quick brown fox".to_string());

    let bpe = Bpe::load(Path::new(&bpe_path)).unwrap_or_else(|e| {
        eprintln!("cannot load BPE {bpe_path}: {e}");
        std::process::exit(1);
    });

    println!("BPE file: {bpe_path}");
    println!("  merges: {}", bpe.merges.len());
    println!("  vocab: {}", bpe.vocab.len());
    println!("  bytes_to_id entries: {}", bpe.bytes_to_id.len());

    let tokens = bpe.encode(&text);
    println!("\nEncoding \"{text}\":");
    println!("  tokens: {:?}", tokens);
    println!("  decoded: \"{}\"", bpe.decode(&tokens));

    // Show first few vocab tokens
    println!("\nFirst 10 vocab tokens:");
    for (i, tok) in bpe.vocab.iter().take(10).enumerate() {
        println!("  {}: {:?}", i, String::from_utf8_lossy(tok));
    }
}

fn cmd_stats(args: &[String]) {
    let data_path = flag(args, "--data").unwrap_or_else(|| {
        eprintln!("--data <file> is required");
        std::process::exit(1);
    });
    let bpe_path = flag(args, "--bpe").unwrap_or_else(|| {
        eprintln!("--bpe <file> is required");
        std::process::exit(1);
    });
    let text = std::fs::read_to_string(&data_path).unwrap_or_else(|e| {
        eprintln!("cannot read data file: {e}");
        std::process::exit(1);
    });
    let bpe = Bpe::load(Path::new(&bpe_path)).unwrap_or_else(|e| {
        eprintln!("cannot load BPE {bpe_path}: {e}");
        std::process::exit(1);
    });
    let tokens = bpe.encode(&text);
    let v = 256 + bpe.vocab.len();
    let n = tokens.len() as f64;

    let mut counts = vec![0u64; v];
    for &t in &tokens {
        counts[t] += 1;
    }
    let mut h1 = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / n;
            h1 -= p * p.ln();
        }
    }

    let mut bi: std::collections::HashMap<(usize, usize), u64> = std::collections::HashMap::new();
    for w in tokens.windows(2) {
        *bi.entry((w[0], w[1])).or_insert(0) += 1;
    }
    let mut h2 = 0.0f64;
    for (&(a, _b), &c) in &bi {
        let p_ab = c as f64 / (n - 1.0);
        let p_a = counts[a] as f64 / n;
        h2 -= p_ab * (p_ab / p_a).ln();
    }

    println!("corpus      : {data_path} ({} bytes)", text.len());
    println!("bpe         : {bpe_path} (vocab {v})");
    println!("tokens      : {}", tokens.len());
    println!("bytes/token : {:.3}", text.len() as f64 / n);
    println!("uniform     : {:.4} nats/token", (v as f64).ln());
    println!("unigram H   : {:.4} nats/token", h1);
    println!("bigram H    : {:.4} nats/token", h2);
    println!("unigram H   : {:.4} nats/byte", h1 / (text.len() as f64 / n));
    println!("bigram H    : {:.4} nats/byte", h2 / (text.len() as f64 / n));
}

fn cmd_info() {
    let cfg = Config::runner_1m();
    let p = Params::zeros(&cfg);
    println!("Runner-1M");
    println!("  parameters : {} (config says {})", p.num_params(), cfg.param_count());
    println!("  vocab      : {}", cfg.vocab);
    println!("  d_model    : {}", cfg.d_model);
    println!("  layers     : {}", cfg.n_layers);
    println!("  heads      : {} (head_dim {})", cfg.n_heads, cfg.head_dim());
    println!("  d_ff       : {}", cfg.d_ff);
    println!("  context    : {} tokens", cfg.max_seq_len);
    println!("  rope_base  : {}", cfg.rope_base);
    println!("  window     : {:?}", cfg.window);
}

fn cmd_train(args: &[String]) {
    let data_path = flag(args, "--data").unwrap_or_else(|| {
        eprintln!("--data <file> is required");
        std::process::exit(1);
    });
    let steps = flag_usize(args, "--steps", 500);
    let seq = flag_usize(args, "--seq", 128);
    let batch = flag_usize(args, "--batch", 1).max(1);
    let lr = flag_f32(args, "--lr", 3e-3);
    let seed = flag_u64(args, "--seed", 1337);
    let out = flag(args, "--out").unwrap_or_else(|| "runner.bin".to_string());
    let window = flag_usize(args, "--window", 0);
    let max_seq = flag_usize(args, "--max-seq", 100_000);
    let log_every = flag_usize(args, "--log-every", 10);
    let wd = flag_f32(args, "--wd", 0.01);
    let clip = flag_f32(args, "--clip", 1.0);
    let save_every = flag_usize(args, "--save-every", 0);
    let init = flag(args, "--init");
    let rope_base = flag_f32(args, "--rope-base", 1_000_000.0);
    let bpe_path = flag(args, "--bpe");
    let bpe_out = flag(args, "--bpe-out");

    let text = std::fs::read_to_string(data_path).unwrap_or_else(|e| {
        eprintln!("cannot read data file: {e}");
        std::process::exit(1);
    });
    
    let bpe = if let Some(ref path) = bpe_path {
        Bpe::load(Path::new(path)).unwrap_or_else(|e| {
            eprintln!("cannot load BPE {path}: {e}");
            std::process::exit(1);
        })
    } else {
        let mut b = Bpe::new();
        b.train(&text, 4096);
        b
    };
    
    if let Some(ref path) = bpe_out {
        bpe.save(Path::new(path)).unwrap_or_else(|e| {
            eprintln!("cannot save BPE {path}: {e}");
            std::process::exit(1);
        });
        eprintln!("saved BPE to {path}");
    }
    
    let ds = Dataset::from_text(&text, &bpe);
    println!("dataset: {} tokens", ds.tokens.len());

    let mut cfg = Config::runner_1m();
    cfg.max_seq_len = max_seq;
    cfg.rope_base = rope_base;
    cfg.window = if window == 0 { None } else { Some(window) };
    cfg.vocab = 256 + bpe.vocab.len();
    if seq > cfg.max_seq_len {
        eprintln!("--seq {seq} exceeds --max-seq {}", cfg.max_seq_len);
        std::process::exit(1);
    }

    let mut rng = Rng::new(seed);
    let mut p = match &init {
        Some(path) => {
            let (icfg, ip) = serialize::load(Path::new(path)).unwrap_or_else(|e| {
                eprintln!("cannot load --init checkpoint {path}: {e}");
                std::process::exit(1);
            });
            if icfg.d_model != cfg.d_model
                || icfg.n_layers != cfg.n_layers
                || icfg.n_heads != cfg.n_heads
                || icfg.d_ff != cfg.d_ff
                || icfg.vocab != cfg.vocab
            {
                eprintln!("--init checkpoint architecture does not match");
                std::process::exit(1);
            }
            println!("resumed weights from {path}");
            ip
        }
        None => Params::init(&cfg, &mut rng),
    };
    let mut opt = AdamW::new(&p, lr, wd);
    println!(
        "training {} ({} params, vocab {}) for {steps} steps, seq={seq}, batch={batch}, lr={lr}",
        if bpe_path.is_some() { "BPE model".to_string() } else { "Runner-1M".to_string() },
        p.num_params(),
        cfg.vocab
    );

    let t0 = Instant::now();
    let mut running = 0.0f32;
    let mut running_n = 0usize;
    let warmup = (steps / 20).max(1).min(50);
    for step in 1..=steps {
        // Linear warmup then cosine decay to 10% of the base learning rate.
        let sched = if step <= warmup {
            step as f32 / warmup as f32
        } else {
            let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
            0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
        };
        opt.lr = lr * sched;
        // Gradient accumulation over `batch` random chunks.
        let mut acc: Option<model::Params> = None;
        let mut loss_sum = 0.0f32;
        for _ in 0..batch {
            let (x, y) = ds.sample_batch(seq, &mut rng);
            let (loss, grad, _cache) = model::forward_backward(&cfg, &p, &x, &y);
            loss_sum += loss;
            match acc.as_mut() {
                None => acc = Some(grad),
                Some(a) => {
                    for (at, gt) in a.tensors_mut().iter_mut().zip(grad.tensors().iter()) {
                        for i in 0..at.len() {
                            at[i] += gt[i];
                        }
                    }
                }
            }
        }
        let mut grad = acc.expect("batch >= 1");
        if batch > 1 {
            let inv = 1.0 / batch as f32;
            for t in grad.tensors_mut() {
                for v in t.iter_mut() {
                    *v *= inv;
                }
            }
        }
        let loss = loss_sum / batch as f32;
        let gnorm = opt.step(&mut p, &grad, clip);
        running += loss;
        running_n += 1;
        if step % log_every == 0 || step == 1 || step == steps {
            let avg = running / running_n as f32;
            let elapsed = t0.elapsed().as_secs_f32();
            println!(
                "step {step:>5}/{steps}  loss {avg:.4}  |g| {gnorm:.3}  {:.2}s  ({:.2} tok/s)",
                elapsed,
                (step * seq * batch) as f32 / elapsed.max(1e-6)
            );
            running = 0.0;
            running_n = 0;
        }
        if save_every > 0 && step % save_every == 0 && step != steps {
            let tmp = format!("{out}.tmp");
            if serialize::save(Path::new(&tmp), &cfg, &p).is_ok() {
                let _ = std::fs::rename(&tmp, &out);
            }
        }
    }

    serialize::save(Path::new(&out), &cfg, &p).unwrap_or_else(|e| {
        eprintln!("failed to save checkpoint: {e}");
        std::process::exit(1);
    });
    println!("saved checkpoint to {out}");
}

fn cmd_generate(args: &[String]) {
    let model_path = flag(args, "--model").unwrap_or_else(|| {
        eprintln!("--model <file> is required");
        std::process::exit(1);
    });
    let prompt = flag(args, "--prompt").unwrap_or_default();
    let n_tokens = flag_usize(args, "--tokens", 200);
    let temp = flag_f32(args, "--temp", 0.8);
    let seed = flag_u64(args, "--seed", 7);
    let bpe_path = flag(args, "--bpe");

    let (cfg, p) = serialize::load(Path::new(&model_path)).unwrap_or_else(|e| {
        eprintln!("cannot load model: {e}");
        std::process::exit(1);
    });

    let bpe = if let Some(path) = bpe_path {
        Bpe::load(Path::new(&path)).unwrap_or_else(|e| {
            eprintln!("cannot load BPE {path}: {e}");
            std::process::exit(1);
        })
    } else {
        // Default: byte-level
        Bpe::new()
    };

    let mut rng = Rng::new(seed);
    let mut tokens = bpe.encode(&prompt);
    if tokens.is_empty() {
        tokens.push(b'\n' as usize);
    }
    let cap = cfg.max_seq_len.min(tokens.len() + n_tokens + 1);
    let mut kv = model::KvCache::new(&cfg, cap);

    // Prefill the prompt.
    let mut logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        logits = model::forward_step(&cfg, &p, tok, pos, &mut kv);
    }

    let mut out = tokens.clone();
    for _ in 0..n_tokens {
        let pos = out.len();
        if pos >= cap {
            break;
        }
        let next = model::sample(&logits, temp, &mut rng);
        out.push(next);
        logits = model::forward_step(&cfg, &p, next, pos, &mut kv);
    }

    print!("{}", bpe.decode(&out));
    println!();
}
