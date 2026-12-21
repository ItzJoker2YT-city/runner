//! Runner: a tiny GPT-style transformer language model.
//!
//! Architecture (pre-norm decoder-only transformer):
//!   token embedding (vocab x d_model)
//!   N x [ RMSNorm -> causal multi-head self-attention (RoPE) -> residual
//!         RMSNorm -> GELU MLP (d_model -> d_ff -> d_model) -> residual ]
//!   RMSNorm -> linear head (d_model -> vocab)
//!
//! Context window: up to `max_seq_len` (default 100,000 tokens). Attention is
//! computed row-by-row (never materializing a T x T matrix), so memory stays
//! O(T * d_model) instead of O(T^2). An optional sliding window (`window`)
//! bounds the cost per token for very long sequences.
//!
//! Forward and backward passes are written by hand (no autograd) and verified
//! against finite differences in the tests at the bottom of this file.

use crate::ops::*;
use crate::util::Rng;

#[derive(Clone, Debug)]
pub struct Config {
    pub vocab: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    /// Maximum context window in tokens.
    pub max_seq_len: usize,
    /// Optional sliding-window size for attention (None = full causal).
    pub window: Option<usize>,
    /// RoPE base frequency. Larger = slower rotation = better long-context extrapolation.
    pub rope_base: f32,
    pub eps: f32,
}

impl Config {
    /// Default "Runner-1M" configuration: 984,192 parameters, 100k context window.
    pub fn runner_1m() -> Self {
        Config {
            vocab: 256, // byte-level default
            d_model: 128,
            n_layers: 4,
            n_heads: 4,
            d_ff: 640,
            max_seq_len: 100_000,
            window: None,
            rope_base: 1_000_000.0,
            eps: 1e-5,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn param_count(&self) -> usize {
        let d = self.d_model;
        let f = self.d_ff;
        let per_layer = d // ln1
            + 4 * d * d // wq, wk, wv, wo
            + d // ln2
            + d * f + f * d; // w1, w2
        self.vocab * d + self.n_layers * per_layer + d + d * self.vocab
    }
}

pub struct LayerParams {
    pub ln1: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ln2: Vec<f32>,
    pub w1: Vec<f32>,
    pub w2: Vec<f32>,
}

pub struct Params {
    pub tok_emb: Vec<f32>,
    pub layers: Vec<LayerParams>,
    pub ln_f: Vec<f32>,
    pub lm_head: Vec<f32>,
}

impl Params {
    /// All-zero parameters (used for gradient accumulation and as a base for `init`).
    pub fn zeros(cfg: &Config) -> Self {
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let layer = || LayerParams {
            ln1: vec![0.0; d],
            wq: vec![0.0; d * d],
            wk: vec![0.0; d * d],
            wv: vec![0.0; d * d],
            wo: vec![0.0; d * d],
            ln2: vec![0.0; d],
            w1: vec![0.0; d * f],
            w2: vec![0.0; f * d],
        };
        Params {
            tok_emb: vec![0.0; cfg.vocab * d],
            layers: (0..cfg.n_layers).map(|_| layer()).collect(),
            ln_f: vec![0.0; d],
            lm_head: vec![0.0; d * cfg.vocab],
        }
    }

    /// GPT-2 style initialization: N(0, 0.02), residual projections scaled by 1/sqrt(2N),
    /// RMSNorm gains initialized to 1.
    pub fn init(cfg: &Config, rng: &mut Rng) -> Self {
        let mut p = Params::zeros(cfg);
        let std = 0.02f32;
        let resid_std = std / (2.0 * cfg.n_layers as f32).sqrt();

        p.ln_f.fill(1.0);
        for l in p.layers.iter_mut() {
            l.ln1.fill(1.0);
            l.ln2.fill(1.0);
        }
        for v in p.tok_emb.iter_mut() {
            *v = rng.normal() * std;
        }
        for v in p.lm_head.iter_mut() {
            *v = rng.normal() * std;
        }
        for l in p.layers.iter_mut() {
            for v in l.wq.iter_mut() {
                *v = rng.normal() * std;
            }
            for v in l.wk.iter_mut() {
                *v = rng.normal() * std;
            }
            for v in l.wv.iter_mut() {
                *v = rng.normal() * std;
            }
            for v in l.wo.iter_mut() {
                *v = rng.normal() * resid_std;
            }
            for v in l.w1.iter_mut() {
                *v = rng.normal() * std;
            }
            for v in l.w2.iter_mut() {
                *v = rng.normal() * resid_std;
            }
        }
        p
    }

    pub fn tensors(&self) -> Vec<&[f32]> {
        let mut v: Vec<&[f32]> = vec![&self.tok_emb, &self.ln_f, &self.lm_head];
        for l in &self.layers {
            v.push(&l.ln1);
            v.push(&l.wq);
            v.push(&l.wk);
            v.push(&l.wv);
            v.push(&l.wo);
            v.push(&l.ln2);
            v.push(&l.w1);
            v.push(&l.w2);
        }
        v
    }

    pub fn tensors_mut(&mut self) -> Vec<&mut [f32]> {
        let mut v: Vec<&mut [f32]> = vec![&mut self.tok_emb, &mut self.ln_f, &mut self.lm_head];
        for l in self.layers.iter_mut() {
            v.push(&mut l.ln1);
            v.push(&mut l.wq);
            v.push(&mut l.wk);
            v.push(&mut l.wv);
            v.push(&mut l.wo);
            v.push(&mut l.ln2);
            v.push(&mut l.w1);
            v.push(&mut l.w2);
        }
        v
    }

    pub fn num_params(&self) -> usize {
        self.tensors().iter().map(|t| t.len()).sum()
    }
}

/// Activations saved from the forward pass, needed for the backward pass.
/// Attention weights are NOT stored (that would be O(T^2)); they are recomputed
/// per query row during the backward pass.
pub struct LayerCache {
    pub ln1_out: Vec<f32>,
    pub rstd1: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>, // (T, D)
    pub x1: Vec<f32>,       // (T, D) after attention residual
    pub ln2_out: Vec<f32>,
    pub rstd2: Vec<f32>,
    pub h1: Vec<f32>, // (T, F) pre-GELU
    pub h2: Vec<f32>, // (T, F) post-GELU
    pub x2: Vec<f32>, // (T, D) layer output
}

pub struct Cache {
    pub tokens: Vec<usize>,
    pub x: Vec<f32>, // (T, D) embeddings
    pub layers: Vec<LayerCache>,
    pub xf: Vec<f32>,     // (T, D) after final norm
    pub rstd_f: Vec<f32>, // (T,)
    pub logits: Vec<f32>, // (T, V)
}

// ---------------------------------------------------------------------------
// Elementwise helpers
// ---------------------------------------------------------------------------

fn rmsnorm(x: &[f32], w: &[f32], t: usize, d: usize, eps: f32, out: &mut [f32], rstd: &mut [f32]) {
    for i in 0..t {
        let row = &x[i * d..(i + 1) * d];
        let mut ss = 0.0f32;
        for &v in row {
            ss += v * v;
        }
        let r = 1.0 / (ss / d as f32 + eps).sqrt();
        rstd[i] = r;
        let orow = &mut out[i * d..(i + 1) * d];
        for j in 0..d {
            orow[j] = row[j] * r * w[j];
        }
    }
}

/// Backward of RMSNorm. Accumulates into `dx`, writes dw into `dw`.
fn rmsnorm_bwd(
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    rstd: &[f32],
    t: usize,
    d: usize,
    dx: &mut [f32],
    dw: &mut [f32],
) {
    for i in 0..t {
        let drow = &dy[i * d..(i + 1) * d];
        let xrow = &x[i * d..(i + 1) * d];
        let r = rstd[i];
        let mut dot = 0.0f32;
        for j in 0..d {
            dot += drow[j] * w[j] * xrow[j];
        }
        let coeff = r * r * r * dot / d as f32;
        let dxrow = &mut dx[i * d..(i + 1) * d];
        for j in 0..d {
            dxrow[j] += drow[j] * w[j] * r - xrow[j] * coeff;
            dw[j] += drow[j] * xrow[j] * r;
        }
    }
}

fn gelu(x: f32) -> f32 {
    let c = 0.797_884_6f32; // sqrt(2/pi)
    let u = c * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

fn gelu_grad(x: f32) -> f32 {
    let c = 0.797_884_6f32;
    let u = c * (x + 0.044715 * x * x * x);
    let t = u.tanh();
    let du = c * (1.0 + 3.0 * 0.044715 * x * x);
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
}

/// Rotary position embedding angle for (position, dim index).
/// Computed in f64 so that positions up to 100k+ keep full precision.
#[inline]
fn rope_theta(pos: usize, i: usize, hd: usize, base: f32) -> (f32, f32) {
    let theta = (pos as f64) / (base as f64).powf(2.0 * i as f64 / hd as f64);
    let (s, c) = theta.sin_cos();
    (s as f32, c as f32)
}

/// Apply rotary position embeddings in place to a (T, D) tensor of heads.
/// `start_pos` is the absolute position of the first row.
fn rope_inplace(x: &mut [f32], t: usize, n_heads: usize, hd: usize, base: f32, start_pos: usize) {
    let half = hd / 2;
    for row in 0..t {
        let pos = start_pos + row;
        for h in 0..n_heads {
            let off = row * n_heads * hd + h * hd;
            for i in 0..half {
                let (s, c) = rope_theta(pos, i, hd, base);
                let a = x[off + i];
                let b = x[off + i + half];
                x[off + i] = a * c - b * s;
                x[off + i + half] = a * s + b * c;
            }
        }
    }
}

/// Backward of RoPE: rotate gradients by the inverse (transpose) rotation.
fn rope_bwd(dx: &mut [f32], t: usize, n_heads: usize, hd: usize, base: f32, start_pos: usize) {
    let half = hd / 2;
    for row in 0..t {
        let pos = start_pos + row;
        for h in 0..n_heads {
            let off = row * n_heads * hd + h * hd;
            for i in 0..half {
                let (s, c) = rope_theta(pos, i, hd, base);
                let a = dx[off + i];
                let b = dx[off + i + half];
                dx[off + i] = a * c + b * s;
                dx[off + i + half] = -a * s + b * c;
            }
        }
    }
}

/// First key index visible to query `i` under the configured window.
#[inline]
fn window_start(cfg: &Config, i: usize) -> usize {
    match cfg.window {
        Some(w) if w > 0 => (i + 1).saturating_sub(w),
        _ => 0,
    }
}

/// Below this sequence length attention uses the matmul formulation, which is
/// ~4x faster but allocates a T x T score matrix. Above it we fall back to the
/// row-by-row path so memory stays O(T * d) for very long contexts.
const ATTN_MATMUL_MAX_T: usize = 2048;

/// (T, D) with D = nh*hd  ->  per-head contiguous (nh, T, hd).
fn split_heads(x: &[f32], t: usize, nh: usize, hd: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; nh * t * hd];
    for i in 0..t {
        for h in 0..nh {
            let src = i * nh * hd + h * hd;
            let dst = h * t * hd + i * hd;
            out[dst..dst + hd].copy_from_slice(&x[src..src + hd]);
        }
    }
    out
}

/// Causal attention via matmuls: S = Q K^T, P = softmax(mask(S)), O = P V.
fn attn_forward_matmul(cfg: &Config, q: &[f32], k: &[f32], v: &[f32], t: usize, out: &mut [f32]) {
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let d = cfg.d_model;
    let scale = 1.0 / (hd as f32).sqrt();
    let qh = split_heads(q, t, nh, hd);
    let kh = split_heads(k, t, nh, hd);
    let vh = split_heads(v, t, nh, hd);
    let mut scores = vec![0.0f32; t * t];
    let mut oh = vec![0.0f32; t * hd];
    for h in 0..nh {
        let qb = &qh[h * t * hd..(h + 1) * t * hd];
        let kb = &kh[h * t * hd..(h + 1) * t * hd];
        let vb = &vh[h * t * hd..(h + 1) * t * hd];
        matmul_da(qb, kb, t, t, hd, &mut scores);
        for i in 0..t {
            let lo = window_start(cfg, i);
            let row = &mut scores[i * t..(i + 1) * t];
            let mut max = f32::NEG_INFINITY;
            for j in lo..=i {
                row[j] *= scale;
                if row[j] > max {
                    max = row[j];
                }
            }
            let mut sum = 0.0f32;
            for j in lo..=i {
                row[j] = (row[j] - max).exp();
                sum += row[j];
            }
            let inv = 1.0 / sum;
            for j in lo..=i {
                row[j] *= inv;
            }
            for j in 0..lo {
                row[j] = 0.0;
            }
            for j in i + 1..t {
                row[j] = 0.0;
            }
        }
        matmul(&scores, vb, t, t, hd, &mut oh);
        for i in 0..t {
            let dst = i * d + h * hd;
            out[dst..dst + hd].copy_from_slice(&oh[i * hd..(i + 1) * hd]);
        }
    }
}

/// Row-by-row causal attention: O(T * window * d) time, O(T * d) memory.
fn attn_forward_rows(cfg: &Config, q: &[f32], k: &[f32], v: &[f32], t: usize, out: &mut [f32]) {
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let d = cfg.d_model;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut scores: Vec<f32> = Vec::new();
    for h in 0..nh {
        for i in 0..t {
            let lo = window_start(cfg, i);
            let n = i + 1 - lo;
            scores.clear();
            scores.resize(n, 0.0);
            let qoff = i * d + h * hd;
            let mut max = f32::NEG_INFINITY;
            for (idx, j) in (lo..=i).enumerate() {
                let koff = j * d + h * hd;
                let mut s = 0.0f32;
                for z in 0..hd {
                    s += q[qoff + z] * k[koff + z];
                }
                s *= scale;
                scores[idx] = s;
                if s > max {
                    max = s;
                }
            }
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            let ooff = i * d + h * hd;
            for (idx, j) in (lo..=i).enumerate() {
                let w = scores[idx] * inv;
                let voff = j * d + h * hd;
                for z in 0..hd {
                    out[ooff + z] += w * v[voff + z];
                }
            }
        }
    }
}

/// Attention backward via matmuls. Accumulates into `dq`, `dk`, `dv`.
fn attn_backward_matmul(
    cfg: &Config,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dattn_out: &[f32],
    t: usize,
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
) {
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let d = cfg.d_model;
    let scale = 1.0 / (hd as f32).sqrt();
    let qh = split_heads(q, t, nh, hd);
    let kh = split_heads(k, t, nh, hd);
    let vh = split_heads(v, t, nh, hd);
    let doh = split_heads(dattn_out, t, nh, hd);
    let mut scores = vec![0.0f32; t * t];
    let mut dp = vec![0.0f32; t * t];
    let mut ds = vec![0.0f32; t * t];
    let mut dqh = vec![0.0f32; t * hd];
    let mut dkh = vec![0.0f32; t * hd];
    let mut dvh = vec![0.0f32; t * hd];
    for h in 0..nh {
        let qb = &qh[h * t * hd..(h + 1) * t * hd];
        let kb = &kh[h * t * hd..(h + 1) * t * hd];
        let vb = &vh[h * t * hd..(h + 1) * t * hd];
        let dob = &doh[h * t * hd..(h + 1) * t * hd];

        // Recompute the attention probabilities.
        matmul_da(qb, kb, t, t, hd, &mut scores);
        for i in 0..t {
            let lo = window_start(cfg, i);
            let row = &mut scores[i * t..(i + 1) * t];
            let mut max = f32::NEG_INFINITY;
            for j in lo..=i {
                row[j] *= scale;
                if row[j] > max {
                    max = row[j];
                }
            }
            let mut sum = 0.0f32;
            for j in lo..=i {
                row[j] = (row[j] - max).exp();
                sum += row[j];
            }
            let inv = 1.0 / sum;
            for j in lo..=i {
                row[j] *= inv;
            }
            for j in 0..lo {
                row[j] = 0.0;
            }
            for j in i + 1..t {
                row[j] = 0.0;
            }
        }

        // dP = dO V^T ; dV = P^T dO
        matmul_da(dob, vb, t, t, hd, &mut dp);
        matmul_db(&scores, dob, t, t, hd, &mut dvh);

        // Softmax backward: dS = P * (dP - rowsum(P * dP))
        for i in 0..t {
            let lo = window_start(cfg, i);
            let prow = &scores[i * t..(i + 1) * t];
            let dprow = &dp[i * t..(i + 1) * t];
            let mut dot = 0.0f32;
            for j in lo..=i {
                dot += prow[j] * dprow[j];
            }
            let dsrow = &mut ds[i * t..(i + 1) * t];
            for j in 0..t {
                dsrow[j] = 0.0;
            }
            for j in lo..=i {
                dsrow[j] = prow[j] * (dprow[j] - dot);
            }
        }

        // dQ = dS K * scale ; dK = dS^T Q * scale
        matmul(&ds, kb, t, t, hd, &mut dqh);
        for x in dqh.iter_mut() {
            *x *= scale;
        }
        matmul_db(&ds, qb, t, t, hd, &mut dkh);
        for x in dkh.iter_mut() {
            *x *= scale;
        }

        for i in 0..t {
            let dst = i * d + h * hd;
            for z in 0..hd {
                dq[dst + z] += dqh[i * hd + z];
                dk[dst + z] += dkh[i * hd + z];
                dv[dst + z] += dvh[i * hd + z];
            }
        }
    }
}

/// Row-by-row attention backward (memory-safe path for very long sequences).
fn attn_backward_rows(
    cfg: &Config,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dattn_out: &[f32],
    t: usize,
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
) {
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let d = cfg.d_model;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut probs: Vec<f32> = Vec::new();
    let mut dattn_row: Vec<f32> = Vec::new();
    for h in 0..nh {
        for i in 0..t {
            let lo = window_start(cfg, i);
            let n = i + 1 - lo;
            probs.clear();
            probs.resize(n, 0.0);
            dattn_row.clear();
            dattn_row.resize(n, 0.0);

            let qoff = i * d + h * hd;
            let ooff = i * d + h * hd;

            let mut max = f32::NEG_INFINITY;
            for (idx, j) in (lo..=i).enumerate() {
                let koff = j * d + h * hd;
                let mut s = 0.0f32;
                for z in 0..hd {
                    s += q[qoff + z] * k[koff + z];
                }
                s *= scale;
                probs[idx] = s;
                if s > max {
                    max = s;
                }
            }
            let mut sum = 0.0f32;
            for s in probs.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            for s in probs.iter_mut() {
                *s *= inv;
            }

            let mut dot = 0.0f32;
            for (idx, j) in (lo..=i).enumerate() {
                let voff = j * d + h * hd;
                let mut s = 0.0f32;
                for z in 0..hd {
                    s += dattn_out[ooff + z] * v[voff + z];
                }
                dattn_row[idx] = s;
                dot += probs[idx] * s;
            }

            for (idx, j) in (lo..=i).enumerate() {
                let p_ij = probs[idx];
                let ds = p_ij * (dattn_row[idx] - dot);
                let koff = j * d + h * hd;
                let voff = j * d + h * hd;
                for z in 0..hd {
                    dq[qoff + z] += ds * k[koff + z] * scale;
                    dk[koff + z] += ds * q[qoff + z] * scale;
                    dv[voff + z] += p_ij * dattn_out[ooff + z];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

pub fn forward(cfg: &Config, p: &Params, tokens: &[usize]) -> Cache {
    let t = tokens.len();
    let d = cfg.d_model;
    let f = cfg.d_ff;
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let v = cfg.vocab;

    let mut x = vec![0.0f32; t * d];
    for (i, &tok) in tokens.iter().enumerate() {
        x[i * d..(i + 1) * d].copy_from_slice(&p.tok_emb[tok * d..(tok + 1) * d]);
    }
    let emb = x.clone();

    let mut layers = Vec::with_capacity(cfg.n_layers);

    for l in 0..cfg.n_layers {
        let lp = &p.layers[l];

        // --- attention block ---
        let mut ln1_out = vec![0.0f32; t * d];
        let mut rstd1 = vec![0.0f32; t];
        rmsnorm(&x, &lp.ln1, t, d, cfg.eps, &mut ln1_out, &mut rstd1);

        let mut q = vec![0.0f32; t * d];
        let mut k = vec![0.0f32; t * d];
        let mut vv = vec![0.0f32; t * d];
        matmul_par(&ln1_out, &lp.wq, t, d, d, &mut q);
        matmul_par(&ln1_out, &lp.wk, t, d, d, &mut k);
        matmul_par(&ln1_out, &lp.wv, t, d, d, &mut vv);

        rope_inplace(&mut q, t, nh, hd, cfg.rope_base, 0);
        rope_inplace(&mut k, t, nh, hd, cfg.rope_base, 0);

        // Causal attention: matmul path for short/medium sequences, row-by-row
        // path for very long ones (keeps memory O(T * d) instead of O(T^2)).
        let mut attn_out = vec![0.0f32; t * d];
        if t <= ATTN_MATMUL_MAX_T {
            attn_forward_matmul(cfg, &q, &k, &vv, t, &mut attn_out);
        } else {
            attn_forward_rows(cfg, &q, &k, &vv, t, &mut attn_out);
        }

        let mut proj = vec![0.0f32; t * d];
        matmul_par(&attn_out, &lp.wo, t, d, d, &mut proj);
        let mut x1 = vec![0.0f32; t * d];
        for i in 0..t * d {
            x1[i] = x[i] + proj[i];
        }

        // --- MLP block ---
        let mut ln2_out = vec![0.0f32; t * d];
        let mut rstd2 = vec![0.0f32; t];
        rmsnorm(&x1, &lp.ln2, t, d, cfg.eps, &mut ln2_out, &mut rstd2);

        let mut h1 = vec![0.0f32; t * f];
        matmul_par(&ln2_out, &lp.w1, t, d, f, &mut h1);
        let mut h2 = vec![0.0f32; t * f];
        for i in 0..t * f {
            h2[i] = gelu(h1[i]);
        }
        let mut mlp_out = vec![0.0f32; t * d];
        matmul_par(&h2, &lp.w2, t, f, d, &mut mlp_out);
        let mut x2 = vec![0.0f32; t * d];
        for i in 0..t * d {
            x2[i] = x1[i] + mlp_out[i];
        }

        layers.push(LayerCache {
            ln1_out,
            rstd1,
            q,
            k,
            v: vv,
            attn_out,
            x1,
            ln2_out,
            rstd2,
            h1,
            h2,
            x2,
        });
        x = layers.last().unwrap().x2.clone();
    }

    let mut xf = vec![0.0f32; t * d];
    let mut rstd_f = vec![0.0f32; t];
    rmsnorm(&x, &p.ln_f, t, d, cfg.eps, &mut xf, &mut rstd_f);

    let mut logits = vec![0.0f32; t * v];
    matmul_par(&xf, &p.lm_head, t, d, v, &mut logits);

    Cache {
        tokens: tokens.to_vec(),
        x: emb,
        layers,
        xf,
        rstd_f,
        logits,
    }
}

// ---------------------------------------------------------------------------
// Incremental decoding with a KV cache (for long-context generation)
// ---------------------------------------------------------------------------

/// Per-layer key/value cache for autoregressive generation.
/// Memory: 2 * n_layers * cap * d_model * 4 bytes
/// (for Runner-1M at 100k context: ~410 MB).
pub struct KvCache {
    pub k: Vec<Vec<f32>>, // per layer, (cap, d)
    pub v: Vec<Vec<f32>>, // per layer, (cap, d)
    pub len: usize,
    pub cap: usize,
}

impl KvCache {
    pub fn new(cfg: &Config, cap: usize) -> Self {
        let d = cfg.d_model;
        KvCache {
            k: (0..cfg.n_layers).map(|_| vec![0.0; cap * d]).collect(),
            v: (0..cfg.n_layers).map(|_| vec![0.0; cap * d]).collect(),
            len: 0,
            cap,
        }
    }
}

/// Process a single token at absolute position `pos` using the KV cache.
/// Returns the logits for the next token (length = vocab).
pub fn forward_step(cfg: &Config, p: &Params, token: usize, pos: usize, kv: &mut KvCache) -> Vec<f32> {
    let d = cfg.d_model;
    let f = cfg.d_ff;
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let v = cfg.vocab;
    let scale = 1.0 / (hd as f32).sqrt();
    assert!(pos < kv.cap, "position {pos} exceeds KV cache capacity {}", kv.cap);

    let mut x = p.tok_emb[token * d..(token + 1) * d].to_vec();

    for l in 0..cfg.n_layers {
        let lp = &p.layers[l];

        // --- attention ---
        let mut ln1 = vec![0.0f32; d];
        let mut rstd = [0.0f32; 1];
        rmsnorm(&x, &lp.ln1, 1, d, cfg.eps, &mut ln1, &mut rstd);

        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; d];
        let mut vv = vec![0.0f32; d];
        matmul(&ln1, &lp.wq, 1, d, d, &mut q);
        matmul(&ln1, &lp.wk, 1, d, d, &mut k);
        matmul(&ln1, &lp.wv, 1, d, d, &mut vv);

        rope_inplace(&mut q, 1, nh, hd, cfg.rope_base, pos);
        rope_inplace(&mut k, 1, nh, hd, cfg.rope_base, pos);

        // append k, v to cache
        kv.k[l][pos * d..(pos + 1) * d].copy_from_slice(&k);
        kv.v[l][pos * d..(pos + 1) * d].copy_from_slice(&vv);

        let lo = window_start(cfg, pos);
        let mut attn_out = vec![0.0f32; d];
        let mut scores = vec![0.0f32; pos + 1 - lo];
        for h in 0..nh {
            let qoff = h * hd;
            let mut max = f32::NEG_INFINITY;
            for (idx, j) in (lo..=pos).enumerate() {
                let koff = j * d + h * hd;
                let mut s = 0.0f32;
                for z in 0..hd {
                    s += q[qoff + z] * kv.k[l][koff + z];
                }
                s *= scale;
                scores[idx] = s;
                if s > max {
                    max = s;
                }
            }
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            for (idx, j) in (lo..=pos).enumerate() {
                let w = scores[idx] * inv;
                let voff = j * d + h * hd;
                for z in 0..hd {
                    attn_out[qoff + z] += w * kv.v[l][voff + z];
                }
            }
        }

        let mut proj = vec![0.0f32; d];
        matmul(&attn_out, &lp.wo, 1, d, d, &mut proj);
        let mut x1 = vec![0.0f32; d];
        for i in 0..d {
            x1[i] = x[i] + proj[i];
        }

        // --- MLP ---
        let mut ln2 = vec![0.0f32; d];
        rmsnorm(&x1, &lp.ln2, 1, d, cfg.eps, &mut ln2, &mut rstd);
        let mut h1 = vec![0.0f32; f];
        matmul(&ln2, &lp.w1, 1, d, f, &mut h1);
        let mut h2 = vec![0.0f32; f];
        for i in 0..f {
            h2[i] = gelu(h1[i]);
        }
        let mut mlp_out = vec![0.0f32; d];
        matmul(&h2, &lp.w2, 1, f, d, &mut mlp_out);
        for i in 0..d {
            x[i] = x1[i] + mlp_out[i];
        }
    }

    kv.len = pos + 1;

    let mut xf = vec![0.0f32; d];
    let mut rstd = [0.0f32; 1];
    rmsnorm(&x, &p.ln_f, 1, d, cfg.eps, &mut xf, &mut rstd);
    let mut logits = vec![0.0f32; v];
    matmul(&xf, &p.lm_head, 1, d, v, &mut logits);
    logits
}

// ---------------------------------------------------------------------------
// Loss + backward
// ---------------------------------------------------------------------------

/// Cross-entropy loss over positions where `targets[i] != usize::MAX`.
/// Returns (mean loss, number of targets).
pub fn cross_entropy(logits: &[f32], targets: &[usize], t: usize, v: usize) -> (f32, usize) {
    let mut loss = 0.0f32;
    let mut n = 0usize;
    for i in 0..t {
        let tgt = targets[i];
        if tgt == usize::MAX {
            continue;
        }
        let row = &logits[i * v..(i + 1) * v];
        let mut max = f32::NEG_INFINITY;
        for &x in row {
            if x > max {
                max = x;
            }
        }
        let mut sum = 0.0f32;
        for &x in row {
            sum += (x - max).exp();
        }
        loss += -(row[tgt] - max) + sum.ln();
        n += 1;
    }
    if n == 0 {
        (0.0, 0)
    } else {
        (loss / n as f32, n)
    }
}

/// Backward pass. `dlogits` is the gradient of the loss wrt logits (T, V).
/// Returns gradients for every parameter (same layout as `Params`).
pub fn backward(cfg: &Config, p: &Params, cache: &Cache, dlogits: &[f32]) -> Params {
    let t = cache.tokens.len();
    let d = cfg.d_model;
    let f = cfg.d_ff;
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let v = cfg.vocab;

    let mut g = Params::zeros(cfg);

    // --- head ---
    let mut dxf = vec![0.0f32; t * d];
    matmul_da_par(dlogits, &p.lm_head, t, d, v, &mut dxf);
    matmul_db_par(&cache.xf, dlogits, t, d, v, &mut g.lm_head);

    // --- final norm (input is the last layer output, or embeddings if 0 layers) ---
    let mut dx = vec![0.0f32; t * d];
    {
        let last_x: &[f32] = if cfg.n_layers == 0 {
            &cache.x
        } else {
            &cache.layers[cfg.n_layers - 1].x2
        };
        rmsnorm_bwd(&dxf, last_x, &p.ln_f, &cache.rstd_f, t, d, &mut dx, &mut g.ln_f);
    }

    // --- layers (reverse) ---
    for l in (0..cfg.n_layers).rev() {
        let lp = &p.layers[l];
        let lc = &cache.layers[l];
        let gl = &mut g.layers[l];

        // MLP: x2 = x1 + h2 @ w2
        let mut dh2 = vec![0.0f32; t * f];
        matmul_da_par(&dx, &lp.w2, t, f, d, &mut dh2);
        matmul_db_par(&lc.h2, &dx, t, f, d, &mut gl.w2);

        let mut dh1 = vec![0.0f32; t * f];
        for i in 0..t * f {
            dh1[i] = dh2[i] * gelu_grad(lc.h1[i]);
        }
        let mut dln2_out = vec![0.0f32; t * d];
        matmul_da_par(&dh1, &lp.w1, t, d, f, &mut dln2_out);
        matmul_db_par(&lc.ln2_out, &dh1, t, d, f, &mut gl.w1);

        // residual + ln2 backward: x1 is the input to ln2
        let mut dx1 = dx.clone();
        rmsnorm_bwd(&dln2_out, &lc.x1, &lp.ln2, &lc.rstd2, t, d, &mut dx1, &mut gl.ln2);

        // attention: x1 = x + attn_out @ wo
        let mut dattn_out = vec![0.0f32; t * d];
        matmul_da_par(&dx1, &lp.wo, t, d, d, &mut dattn_out);
        matmul_db_par(&lc.attn_out, &dx1, t, d, d, &mut gl.wo);

        // attention backward per head
        let mut dq = vec![0.0f32; t * d];
        let mut dk = vec![0.0f32; t * d];
        let mut dv = vec![0.0f32; t * d];
        if t <= ATTN_MATMUL_MAX_T {
            attn_backward_matmul(cfg, &lc.q, &lc.k, &lc.v, &dattn_out, t, &mut dq, &mut dk, &mut dv);
        } else {
            attn_backward_rows(cfg, &lc.q, &lc.k, &lc.v, &dattn_out, t, &mut dq, &mut dk, &mut dv);
        }

        rope_bwd(&mut dq, t, nh, hd, cfg.rope_base, 0);
        rope_bwd(&mut dk, t, nh, hd, cfg.rope_base, 0);

        let mut dln1_out = vec![0.0f32; t * d];
        matmul_da_par(&dq, &lp.wq, t, d, d, &mut dln1_out);
        matmul_db_par(&lc.ln1_out, &dq, t, d, d, &mut gl.wq);
        let mut tmp = vec![0.0f32; t * d];
        matmul_da_par(&dk, &lp.wk, t, d, d, &mut tmp);
        for i in 0..t * d {
            dln1_out[i] += tmp[i];
        }
        matmul_db_par(&lc.ln1_out, &dk, t, d, d, &mut gl.wk);
        tmp.fill(0.0);
        matmul_da_par(&dv, &lp.wv, t, d, d, &mut tmp);
        for i in 0..t * d {
            dln1_out[i] += tmp[i];
        }
        matmul_db_par(&lc.ln1_out, &dv, t, d, d, &mut gl.wv);

        // residual + ln1 backward: input to ln1 is the layer input
        let layer_in: &[f32] = if l == 0 {
            &cache.x
        } else {
            &cache.layers[l - 1].x2
        };
        let mut dx_new = dx1;
        rmsnorm_bwd(&dln1_out, layer_in, &lp.ln1, &lc.rstd1, t, d, &mut dx_new, &mut gl.ln1);
        dx = dx_new;
    }

    // --- token embeddings ---
    for (i, &tok) in cache.tokens.iter().enumerate() {
        let drow = &dx[i * d..(i + 1) * d];
        let grow = &mut g.tok_emb[tok * d..(tok + 1) * d];
        for j in 0..d {
            grow[j] += drow[j];
        }
    }

    g
}

/// Build dlogits for cross-entropy loss (mean over valid targets).
pub fn dlogits_ce(logits: &[f32], targets: &[usize], t: usize, v: usize) -> (Vec<f32>, f32, usize) {
    let (loss, n) = cross_entropy(logits, targets, t, v);
    let mut dl = vec![0.0f32; t * v];
    if n == 0 {
        return (dl, loss, 0);
    }
    let inv = 1.0 / n as f32;
    for i in 0..t {
        let tgt = targets[i];
        if tgt == usize::MAX {
            continue;
        }
        let row = &logits[i * v..(i + 1) * v];
        let mut max = f32::NEG_INFINITY;
        for &x in row {
            if x > max {
                max = x;
            }
        }
        let mut sum = 0.0f32;
        for &x in row {
            sum += (x - max).exp();
        }
        let drow = &mut dl[i * v..(i + 1) * v];
        for j in 0..v {
            drow[j] = (row[j] - max).exp() / sum * inv;
        }
        drow[tgt] -= inv;
    }
    (dl, loss, n)
}

/// Full training step helper: forward + loss + backward.
/// Returns (loss, grad, cache).
pub fn forward_backward(
    cfg: &Config,
    p: &Params,
    tokens: &[usize],
    targets: &[usize],
) -> (f32, Params, Cache) {
    let cache = forward(cfg, p, tokens);
    let t = tokens.len();
    let (dl, loss, _n) = dlogits_ce(&cache.logits, targets, t, cfg.vocab);
    let grad = backward(cfg, p, &cache, &dl);
    (loss, grad, cache)
}

/// Greedy / temperature sampling from a logits vector.
pub fn sample(logits: &[f32], temperature: f32, rng: &mut Rng) -> usize {
    let v = logits.len();
    if temperature <= 0.0 {
        let mut best = 0;
        let mut bv = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > bv {
                bv = x;
                best = i;
            }
        }
        return best;
    }
    let mut max = f32::NEG_INFINITY;
    for &x in logits {
        if x > max {
            max = x;
        }
    }
    let mut probs = vec![0.0f32; v];
    let mut sum = 0.0f32;
    for i in 0..v {
        probs[i] = ((logits[i] - max) / temperature).exp();
        sum += probs[i];
    }
    let mut r = rng.next_f32() * sum;
    for i in 0..v {
        r -= probs[i];
        if r <= 0.0 {
            return i;
        }
    }
    v - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> Config {
        Config {
            vocab: 11,
            d_model: 8,
            n_layers: 2,
            n_heads: 2,
            d_ff: 16,
            max_seq_len: 6,
            window: None,
            rope_base: 10000.0,
            eps: 1e-5,
        }
    }

    fn loss_of(cfg: &Config, p: &Params, tokens: &[usize], targets: &[usize]) -> f32 {
        let cache = forward(cfg, p, tokens);
        let (loss, _) = cross_entropy(&cache.logits, targets, tokens.len(), cfg.vocab);
        loss
    }

    #[test]
    fn param_count_matches_config() {
        let cfg = Config::runner_1m();
        let p = Params::zeros(&cfg);
        assert_eq!(p.num_params(), cfg.param_count());
        assert_eq!(p.num_params(), 984_192);
        assert_eq!(cfg.max_seq_len, 100_000);
    }

    #[test]
    fn forward_shapes_and_finite() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(1);
        let p = Params::init(&cfg, &mut rng);
        let tokens = vec![1, 2, 3, 4, 5];
        let cache = forward(&cfg, &p, &tokens);
        assert_eq!(cache.logits.len(), 5 * cfg.vocab);
        assert!(cache.logits.iter().all(|x| x.is_finite()));
        // causal: changing a later token must not change earlier logits
        let tokens2 = vec![1, 2, 3, 4, 9];
        let cache2 = forward(&cfg, &p, &tokens2);
        for i in 0..4 * cfg.vocab {
            assert!((cache.logits[i] - cache2.logits[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn kv_cache_matches_full_forward() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(7);
        let p = Params::init(&cfg, &mut rng);
        let tokens = vec![1, 2, 3, 4, 5];
        let full = forward(&cfg, &p, &tokens);
        let mut kv = KvCache::new(&cfg, 16);
        for (pos, &tok) in tokens.iter().enumerate() {
            let logits = forward_step(&cfg, &p, tok, pos, &mut kv);
            let want = &full.logits[pos * cfg.vocab..(pos + 1) * cfg.vocab];
            for j in 0..cfg.vocab {
                assert!(
                    (logits[j] - want[j]).abs() < 1e-4,
                    "kv mismatch at pos {pos} dim {j}: {} vs {}",
                    logits[j],
                    want[j]
                );
            }
        }
    }

    #[test]
    fn sliding_window_attention_is_causal_and_bounded() {
        let mut cfg = tiny_cfg();
        cfg.window = Some(2);
        let mut rng = Rng::new(3);
        let p = Params::init(&cfg, &mut rng);
        let tokens = vec![1, 2, 3, 4, 5];
        let cache = forward(&cfg, &p, &tokens);
        assert!(cache.logits.iter().all(|x| x.is_finite()));
        // changing token 0 must not affect position 4 when window = 2
        let tokens2 = vec![9, 2, 3, 4, 5];
        let cache2 = forward(&cfg, &p, &tokens2);
        for j in 0..cfg.vocab {
            let a = cache.logits[4 * cfg.vocab + j];
            let b = cache2.logits[4 * cfg.vocab + j];
            assert!((a - b).abs() < 1e-5, "window leak at dim {j}: {a} vs {b}");
        }
    }

    #[test]
    fn gradient_check() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(42);
        let p = Params::init(&cfg, &mut rng);
        let tokens = vec![1, 2, 3, 4, 5];
        let targets = vec![2, 3, 4, 5, 6];

        let cache = forward(&cfg, &p, &tokens);
        let (dl, _loss, _) = dlogits_ce(&cache.logits, &targets, tokens.len(), cfg.vocab);
        let grad = backward(&cfg, &p, &cache, &dl);

        // f32 loss has ~1e-7 relative resolution; eps=1e-3 keeps truncation error
        // small while the 1e-2 floor in the denominator absorbs rounding noise on
        // near-zero gradients.
        let eps = 1e-3f32;
        let mut max_rel = 0.0f32;
        let mut checked = 0usize;

        let names = param_names(&cfg);
        let mut p2 = Params::zeros(&cfg);
        for (dst, src) in p2.tensors_mut().iter_mut().zip(p.tensors().iter()) {
            dst.copy_from_slice(src);
        }
        let mut p2_tensors: Vec<Vec<f32>> = p2.tensors().iter().map(|t| t.to_vec()).collect();
        let grad_tensors: Vec<Vec<f32>> = grad.tensors().iter().map(|t| t.to_vec()).collect();
        for (ti, (tensor, g_tensor)) in p2_tensors.iter_mut().zip(grad_tensors.iter()).enumerate() {
            let n = tensor.len();
            let step = (n / 7).max(1);
            let mut i = 0;
            while i < n {
                let orig = tensor[i];
                tensor[i] = orig + eps;
                {
                    let mut dsts = p2.tensors_mut();
                    dsts[ti].copy_from_slice(tensor);
                }
                let lp = loss_of(&cfg, &p2, &tokens, &targets);
                tensor[i] = orig - eps;
                {
                    let mut dsts = p2.tensors_mut();
                    dsts[ti].copy_from_slice(tensor);
                }
                let lm = loss_of(&cfg, &p2, &tokens, &targets);
                tensor[i] = orig;
                {
                    let mut dsts = p2.tensors_mut();
                    dsts[ti].copy_from_slice(tensor);
                }
                let num = (lp - lm) / (2.0 * eps);
                let ana = g_tensor[i];
                let denom = num.abs().max(ana.abs()).max(1e-2);
                let rel = (num - ana).abs() / denom;
                if rel > max_rel {
                    max_rel = rel;
                }
                // f32 finite differences carry ~1e-5 absolute noise, so accept either
                // a small relative error or a difference below the noise floor.
                let abs_diff = (num - ana).abs();
                assert!(
                    rel < 2e-2 || abs_diff < 1e-3,
                    "grad mismatch in {}[{}]: numeric={} analytic={} rel={} abs={}",
                    names[ti],
                    i,
                    num,
                    ana,
                    rel,
                    abs_diff
                );
                checked += 1;
                i += step;
            }
        }
        assert!(checked > 20, "too few gradient checks: {checked}");
        eprintln!("gradient check passed: {checked} entries, max rel err {max_rel:.4}");
    }

    #[test]
    fn gradient_check_full_scale() {
        let cfg = Config::runner_1m();
        let mut rng = Rng::new(1234);
        let p = Params::init(&cfg, &mut rng);
        let tokens: Vec<usize> = vec![65, 66, 67, 68, 69, 70];
        let targets: Vec<usize> = vec![66, 67, 68, 69, 70, 71];

        let cache = forward(&cfg, &p, &tokens);
        let (dl, _loss, _) = dlogits_ce(&cache.logits, &targets, tokens.len(), cfg.vocab);
        let grad = backward(&cfg, &p, &cache, &dl);

        let eps = 1e-3f32;
        let names = param_names(&cfg);
        let mut p2 = Params::zeros(&cfg);
        for (dst, src) in p2.tensors_mut().iter_mut().zip(p.tensors().iter()) {
            dst.copy_from_slice(src);
        }
        let mut p2_tensors: Vec<Vec<f32>> = p2.tensors().iter().map(|t| t.to_vec()).collect();
        let grad_tensors: Vec<Vec<f32>> = grad.tensors().iter().map(|t| t.to_vec()).collect();
        let mut max_rel = 0.0f32;
        let mut checked = 0usize;
        for (ti, (tensor, g_tensor)) in p2_tensors.iter_mut().zip(grad_tensors.iter()).enumerate() {
            let n = tensor.len();
            let step = (n / 5).max(1);
            let mut i = 0;
            while i < n {
                let orig = tensor[i];
                tensor[i] = orig + eps;
                {
                    let mut dsts = p2.tensors_mut();
                    dsts[ti].copy_from_slice(tensor);
                }
                let lp = loss_of(&cfg, &p2, &tokens, &targets);
                tensor[i] = orig - eps;
                {
                    let mut dsts = p2.tensors_mut();
                    dsts[ti].copy_from_slice(tensor);
                }
                let lm = loss_of(&cfg, &p2, &tokens, &targets);
                tensor[i] = orig;
                {
                    let mut dsts = p2.tensors_mut();
                    dsts[ti].copy_from_slice(tensor);
                }
                let num = (lp - lm) / (2.0 * eps);
                let ana = g_tensor[i];
                let denom = num.abs().max(ana.abs()).max(1e-2);
                let rel = (num - ana).abs() / denom;
                if rel > max_rel {
                    max_rel = rel;
                }
                let abs_diff = (num - ana).abs();
                assert!(
                    rel < 5e-2 || abs_diff < 1e-3,
                    "grad mismatch in {}[{}]: numeric={} analytic={} rel={} abs={}",
                    names[ti],
                    i,
                    num,
                    ana,
                    rel,
                    abs_diff
                );
                checked += 1;
                i += step;
            }
        }
        eprintln!("full-scale gradient check passed: {checked} entries, max rel err {max_rel:.4}");
    }

    fn param_names(cfg: &Config) -> Vec<String> {
        let mut v = vec!["tok_emb".to_string(), "ln_f".to_string(), "lm_head".to_string()];
        for l in 0..cfg.n_layers {
            for n in ["ln1", "wq", "wk", "wv", "wo", "ln2", "w1", "w2"] {
                v.push(format!("layers[{l}].{n}"));
            }
        }
        v
    }
}


#[cfg(test)]
mod bench {
    use super::*;
    use std::time::Instant;

    #[test]
    #[ignore]
    fn bench_phases() {
        let cfg = Config::runner_1m();
        let mut rng = Rng::new(1);
        let p = Params::init(&cfg, &mut rng);
        for t in [128usize, 256, 512] {
            let tokens: Vec<usize> = (0..t).map(|i| (i * 7 + 3) % 256).collect();
            let targets: Vec<usize> = (0..t).map(|i| (i * 7 + 4) % 256).collect();
            let t0 = Instant::now();
            let cache = forward(&cfg, &p, &tokens);
            let tf = t0.elapsed().as_secs_f64();
            let (dl, _loss, _) = dlogits_ce(&cache.logits, &targets, t, cfg.vocab);
            let t1 = Instant::now();
            let _g = backward(&cfg, &p, &cache, &dl);
            let tb = t1.elapsed().as_secs_f64();
            eprintln!("T={t}: forward {tf:.3}s backward {tb:.3}s total {:.3}s ({:.1} tok/s)",
                tf + tb, t as f64 / (tf + tb));
        }
    }
}
