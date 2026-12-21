//! Low-level dense linear algebra kernels (f32, row-major).
//!
//! All matrices are flat row-major slices:
//!   A: (m, k), B: (k, n), C: (m, n)
//!
//! The `*_par` variants split work across threads with `std::thread::scope`
//! when the problem is large enough to amortize the spawn cost.

use std::thread;

fn num_threads() -> usize {
    // Thread spawn cost dominates for these small matrices, so single-threaded
    // is the default. Override with RUNNER_THREADS=N for large batches/seqs.
    if let Ok(v) = std::env::var("RUNNER_THREADS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.max(1);
        }
    }
    1
}

/// C = A @ B
pub fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    out[..m * n].fill(0.0);
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let orow = &mut out[i * n..(i + 1) * n];
        for p in 0..k {
            let av = arow[p];
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                orow[j] += av * brow[j];
            }
        }
    }
}

/// Parallel C = A @ B (falls back to `matmul` for small problems).
pub fn matmul_par(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    let threads = num_threads();
    if threads <= 1 || m < 2 || m * k * n < 1_500_000 {
        matmul(a, b, m, k, n, out);
        return;
    }
    out[..m * n].fill(0.0);
    let chunk = (m + threads - 1) / threads;
    thread::scope(|s| {
        for (ci, ochunk) in out[..m * n].chunks_mut(chunk * n).enumerate() {
            let start = ci * chunk;
            let rows = ochunk.len() / n;
            let a_slice = &a[start * k..(start + rows) * k];
            s.spawn(move || {
                for i in 0..rows {
                    let arow = &a_slice[i * k..(i + 1) * k];
                    let orow = &mut ochunk[i * n..(i + 1) * n];
                    for p in 0..k {
                        let av = arow[p];
                        let brow = &b[p * n..(p + 1) * n];
                        for j in 0..n {
                            orow[j] += av * brow[j];
                        }
                    }
                }
            });
        }
    });
}

/// dA = dC @ B^T   (dC: m x n, B: k x n, dA: m x k)
///
/// B is transposed once into a contiguous (n, k) buffer so the inner loop
/// walks memory sequentially; the naive dot-product form runs ~17x slower
/// because every `brow[j]` access is a strided read.
pub fn matmul_da(dc: &[f32], b: &[f32], m: usize, k: usize, n: usize, da: &mut [f32]) {
    let mut bt = vec![0.0f32; n * k];
    for p in 0..k {
        let brow = &b[p * n..(p + 1) * n];
        for j in 0..n {
            bt[j * k + p] = brow[j];
        }
    }
    da[..m * k].fill(0.0);
    for i in 0..m {
        let drow = &dc[i * n..(i + 1) * n];
        let arow = &mut da[i * k..(i + 1) * k];
        for j in 0..n {
            let av = drow[j];
            let brow = &bt[j * k..(j + 1) * k];
            for p in 0..k {
                arow[p] += av * brow[p];
            }
        }
    }
}

/// Parallel dA = dC @ B^T.
pub fn matmul_da_par(dc: &[f32], b: &[f32], m: usize, k: usize, n: usize, da: &mut [f32]) {
    let threads = num_threads();
    if threads <= 1 || m < 2 || m * k * n < 1_500_000 {
        matmul_da(dc, b, m, k, n, da);
        return;
    }
    let mut bt = vec![0.0f32; n * k];
    for p in 0..k {
        let brow = &b[p * n..(p + 1) * n];
        for j in 0..n {
            bt[j * k + p] = brow[j];
        }
    }
    da[..m * k].fill(0.0);
    let chunk = (m + threads - 1) / threads;
    thread::scope(|s| {
        for (ci, achunk) in da[..m * k].chunks_mut(chunk * k).enumerate() {
            let start = ci * chunk;
            let rows = achunk.len() / k;
            let dc_slice = &dc[start * n..(start + rows) * n];
            let bt_ref = &bt;
            s.spawn(move || {
                for i in 0..rows {
                    let drow = &dc_slice[i * n..(i + 1) * n];
                    let arow = &mut achunk[i * k..(i + 1) * k];
                    for j in 0..n {
                        let av = drow[j];
                        let brow = &bt_ref[j * k..(j + 1) * k];
                        for p in 0..k {
                            arow[p] += av * brow[p];
                        }
                    }
                }
            });
        }
    });
}

/// dB = A^T @ dC   (A: m x k, dC: m x n, dB: k x n)
pub fn matmul_db(a: &[f32], dc: &[f32], m: usize, k: usize, n: usize, db: &mut [f32]) {
    db[..k * n].fill(0.0);
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let drow = &dc[i * n..(i + 1) * n];
        for p in 0..k {
            let av = arow[p];
            if av == 0.0 {
                continue;
            }
            let brow = &mut db[p * n..(p + 1) * n];
            for j in 0..n {
                brow[j] += av * drow[j];
            }
        }
    }
}

/// Parallel dB = A^T @ dC.
pub fn matmul_db_par(a: &[f32], dc: &[f32], m: usize, k: usize, n: usize, db: &mut [f32]) {
    let threads = num_threads();
    if threads <= 1 || k < 2 || m * k * n < 1_500_000 {
        matmul_db(a, dc, m, k, n, db);
        return;
    }
    db[..k * n].fill(0.0);
    let chunk = (k + threads - 1) / threads;
    thread::scope(|s| {
        for (ci, bchunk) in db[..k * n].chunks_mut(chunk * n).enumerate() {
            let pstart = ci * chunk;
            let prows = bchunk.len() / n;
            s.spawn(move || {
                for pi in 0..prows {
                    let p = pstart + pi;
                    let brow = &mut bchunk[pi * n..(pi + 1) * n];
                    for i in 0..m {
                        let av = a[i * k + p];
                        if av == 0.0 {
                            continue;
                        }
                        let drow = &dc[i * n..(i + 1) * n];
                        for j in 0..n {
                            brow[j] += av * drow[j];
                        }
                    }
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0;
                for p in 0..k {
                    s += a[i * k + p] * b[p * n + j];
                }
                out[i * n + j] = s;
            }
        }
        out
    }

    #[test]
    fn matmul_matches_naive() {
        let (m, k, n) = (7, 5, 9);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.11).cos()).collect();
        let mut out = vec![0.0; m * n];
        matmul(&a, &b, m, k, n, &mut out);
        let want = naive(&a, &b, m, k, n);
        for i in 0..m * n {
            assert!((out[i] - want[i]).abs() < 1e-4, "mismatch at {i}");
        }
    }

    #[test]
    fn matmul_par_matches_naive() {
        let (m, k, n) = (64, 128, 128);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.013).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.017).cos()).collect();
        let mut out = vec![0.0; m * n];
        matmul_par(&a, &b, m, k, n, &mut out);
        let want = naive(&a, &b, m, k, n);
        for i in 0..m * n {
            assert!((out[i] - want[i]).abs() < 1e-2, "mismatch at {i}");
        }
    }

    #[test]
    fn da_db_are_transposes() {
        let (m, k, n) = (4, 3, 5);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.7).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.3).cos()).collect();
        let dc: Vec<f32> = (0..m * n).map(|i| (i as f32 * 0.5).sin()).collect();

        let mut da = vec![0.0; m * k];
        matmul_da(&dc, &b, m, k, n, &mut da);
        // da[i][p] = sum_j dc[i][j] * b[p][j]
        for i in 0..m {
            for p in 0..k {
                let mut s = 0.0;
                for j in 0..n {
                    s += dc[i * n + j] * b[p * n + j];
                }
                assert!((da[i * k + p] - s).abs() < 1e-4);
            }
        }

        let mut db = vec![0.0; k * n];
        matmul_db(&a, &dc, m, k, n, &mut db);
        for p in 0..k {
            for j in 0..n {
                let mut s = 0.0;
                for i in 0..m {
                    s += a[i * k + p] * dc[i * n + j];
                }
                assert!((db[p * n + j] - s).abs() < 1e-4);
            }
        }
    }
}
