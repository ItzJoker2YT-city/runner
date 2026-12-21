//! Binary checkpoint format for Runner.
//!
//! Layout (little-endian):
//!   magic: 8 bytes "RUNNER01"
//!   vocab, d_model, n_layers, n_heads, d_ff, max_seq_len, window (u32, 0 = none),
//!   rope_base (f32), eps (f32)
//!   then each parameter tensor as raw f32 values in the order of `Params::tensors()`.

use crate::model::{Config, LayerParams, Params};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"RUNNER01";

pub fn save(path: &Path, cfg: &Config, p: &Params) -> std::io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    w.write_all(MAGIC)?;
    for v in [
        cfg.vocab,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.d_ff,
        cfg.max_seq_len,
        cfg.window.unwrap_or(0),
    ] {
        w.write_all(&(v as u32).to_le_bytes())?;
    }
    w.write_all(&cfg.rope_base.to_le_bytes())?;
    w.write_all(&cfg.eps.to_le_bytes())?;
    for t in p.tensors() {
        for &x in t {
            w.write_all(&x.to_le_bytes())?;
        }
    }
    w.flush()
}

pub fn load(path: &Path) -> std::io::Result<(Config, Params)> {
    let f = File::open(path)?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "not a Runner checkpoint (bad magic)",
        ));
    }
    let mut u = [0u32; 7];
    for slot in u.iter_mut() {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        *slot = u32::from_le_bytes(b);
    }
    let mut f4 = [0u8; 4];
    r.read_exact(&mut f4)?;
    let rope_base = f32::from_le_bytes(f4);
    r.read_exact(&mut f4)?;
    let eps = f32::from_le_bytes(f4);

    let cfg = Config {
        vocab: u[0] as usize,
        d_model: u[1] as usize,
        n_layers: u[2] as usize,
        n_heads: u[3] as usize,
        d_ff: u[4] as usize,
        max_seq_len: u[5] as usize,
        window: if u[6] == 0 { None } else { Some(u[6] as usize) },
        rope_base,
        eps,
    };

    let mut p = Params::zeros(&cfg);
    for t in p.tensors_mut() {
        for x in t.iter_mut() {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            *x = f32::from_le_bytes(b);
        }
    }
    Ok((cfg, p))
}

#[allow(dead_code)]
fn _assert_layer_params_used(_: &LayerParams) {}
