//! AdamW optimizer with global gradient-norm clipping.

use crate::model::Params;

pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub t: usize,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamW {
    pub fn new(p: &Params, lr: f32, weight_decay: f32) -> Self {
        let shapes: Vec<usize> = p.tensors().iter().map(|t| t.len()).collect();
        AdamW {
            lr,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay,
            t: 0,
            m: shapes.iter().map(|&n| vec![0.0; n]).collect(),
            v: shapes.iter().map(|&n| vec![0.0; n]).collect(),
        }
    }

    /// Global L2 norm of all gradients.
    pub fn grad_norm(g: &Params) -> f32 {
        let mut s = 0.0f64;
        for t in g.tensors() {
            for &x in t {
                s += (x as f64) * (x as f64);
            }
        }
        s.sqrt() as f32
    }

    /// One AdamW step. Returns the gradient norm before clipping.
    pub fn step(&mut self, p: &mut Params, g: &Params, max_grad_norm: f32) -> f32 {
        self.t += 1;
        let norm = Self::grad_norm(g);
        let clip = if max_grad_norm > 0.0 && norm > max_grad_norm {
            max_grad_norm / (norm + 1e-6)
        } else {
            1.0
        };

        let bc1 = 1.0 - self.beta1.powi(self.t as i32);
        let bc2 = 1.0 - self.beta2.powi(self.t as i32);
        let step_size = self.lr * (1.0 - bc2).sqrt() / bc1;

        let mut p_tensors = p.tensors_mut();
        let g_tensors = g.tensors();
        for (ti, (pt, gt)) in p_tensors.iter_mut().zip(g_tensors.iter()).enumerate() {
            let m = &mut self.m[ti];
            let v = &mut self.v[ti];
            for i in 0..pt.len() {
                let gi = gt[i] * clip;
                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * gi;
                v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * gi * gi;
                // decoupled weight decay (skip 1-D norm/bias-like params)
                if self.weight_decay > 0.0 && pt.len() > 64 {
                    pt[i] -= self.lr * self.weight_decay * pt[i];
                }
                pt[i] -= step_size * m[i] / (v[i].sqrt() + self.eps);
            }
        }
        norm
    }
}
