//! Training data: a flat token stream with random contiguous chunks.

use crate::tokenizer::Bpe;
use crate::util::Rng;

pub struct Dataset {
    pub tokens: Vec<usize>,
}

impl Dataset {
    pub fn from_text(text: &str, bpe: &Bpe) -> Self {
        Dataset {
            tokens: bpe.encode(text),
        }
    }

    /// Sample a random (input, target) pair of length `seq_len`.
    /// Targets are the inputs shifted by one.
    pub fn sample_batch(&self, seq_len: usize, rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
        let n = self.tokens.len();
        assert!(n > seq_len + 1, "dataset too small: {} tokens, need > {}", n, seq_len + 1);
        let start = rng.gen_range(0, n - seq_len - 1);
        let x = self.tokens[start..start + seq_len].to_vec();
        let y = self.tokens[start + 1..start + seq_len + 1].to_vec();
        (x, y)
    }
}
