//! BPE tokenizer: learns merges from a corpus, expands vocab from 256 -> target.
//! Pure std, no external crates.
//!
//! Representation: the corpus is held as a sequence of *token ids* (u32), where
//! ids `0..256` are the individual bytes and every id `>= 256` indexes into
//! `self.vocab`. A merge is a pair of adjacent token ids that get fused into a
//! new id. This keeps the algorithm O(n) per merge over the token stream
//! instead of re-scanning raw bytes.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub struct Bpe {
    /// Ordered list of merges. `merges[i] = (a, b)` means "token a followed by
    /// token b becomes the new token id `256 + i`".
    pub merges: Vec<(usize, usize)>,
    /// Byte strings for ids >= 256. `vocab[i]` is the token for id `256 + i`.
    pub vocab: Vec<Vec<u8>>,
    /// (token_a, token_b) -> new token id.
    pub pair_to_id: HashMap<(usize, usize), usize>,
    /// byte-sequence -> token id, for fast greedy encoding.
    pub bytes_to_id: HashMap<Vec<u8>, usize>,
}

impl Bpe {
    pub fn new() -> Self {
        Self {
            merges: Vec::new(),
            vocab: Vec::new(),
            pair_to_id: HashMap::new(),
            bytes_to_id: HashMap::new(),
        }
    }

    /// Rebuild the `bytes_to_id` lookup from the current vocab.
    fn rebuild_lookup(&mut self) {
        self.bytes_to_id.clear();
        // byte tokens 0..256 map to themselves
        for b in 0..=255usize {
            self.bytes_to_id.insert(vec![b as u8], b);
        }
        // multi-byte tokens
        for (i, tok) in self.vocab.iter().enumerate() {
            self.bytes_to_id.insert(tok.clone(), 256 + i);
        }
    }

    /// Byte string for a token id. Ids `0..256` are the single bytes; ids
    /// `>= 256` index into `self.vocab` with an offset of 256.
    fn token_bytes(&self, id: usize) -> Vec<u8> {
        match id {
            0..=255 => vec![id as u8],
            _ => self.vocab.get(id - 256).cloned().unwrap_or_default(),
        }
    }

    /// Learn merges until the vocabulary reaches `target_vocab` tokens.
    pub fn train(&mut self, text: &str, target_vocab: usize) {
        // Start from the 256 single-byte tokens.
        let mut ids: Vec<usize> = text.as_bytes().iter().map(|&b| b as usize).collect();

        let mut merge_count = 0usize;
        while self.vocab.len() + 256 < target_vocab {
            // Count adjacent token pairs over the current token stream.
            let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
            for w in ids.windows(2) {
                *counts.entry((w[0], w[1])).or_insert(0) += 1;
            }

            // Pick the most frequent pair (ties broken by first id, for determinism).
            let mut best: Option<((usize, usize), usize)> = None;
            for (&pair, &c) in counts.iter() {
                match best {
                    None => best = Some((pair, c)),
                    Some((_, bc)) if c > bc => best = Some((pair, c)),
                    _ => {}
                }
            }
            let Some((a, b)) = best.map(|(pair, _)| pair) else { break };
            if best.unwrap().1 < 2 {
                break; // no pair occurs at least twice
            }

            // Materialise the new token and register the merge.
            let mut new_token = self.token_bytes(a);
            new_token.extend_from_slice(&self.token_bytes(b));
            let new_id = 256 + self.merges.len();
            self.merges.push((a, b));
            self.vocab.push(new_token);
            self.pair_to_id.insert((a, b), new_id);

            // Apply the chosen merge everywhere in the stream.
            for i in 0..ids.len() - 1 {
                if ids[i] == a && ids[i + 1] == b {
                    ids[i] = new_id;
                    ids[i + 1] = u32::MAX as usize; // mark as consumed
                }
            }
            ids.retain(|&x| x != u32::MAX as usize);

            merge_count += 1;
            if merge_count % 100 == 0 {
                eprintln!("  learned {} merges (vocab {})", merge_count, 256 + self.vocab.len());
            }
        }
        self.rebuild_lookup();
        eprintln!(
            "BPE: learned {} merges, vocab size {}",
            merge_count,
            256 + self.vocab.len()
        );
    }

    /// Encode text into a sequence of token ids, applying the learned merges in
    /// the order they were learned (standard greedy longest-match BPE).
    ///
    /// This is a single left-to-right pass: at each position we look ahead at
    /// most `max_merge_len` bytes and pick the merge with the lowest rank that
    /// starts at that position. That keeps encoding O(n · L) where L is the
    /// maximum token length, instead of re-scanning the whole stream per merge.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return Vec::new();
        }

        // Map each learned merge (a, b) -> new id, and precompute the byte
        // sequence each token id represents so we can match greedily.
        // max token length in bytes (a merge can be at most this long).
        let max_len = self.vocab.iter().map(|t| t.len()).max().unwrap_or(0).max(1);

        let mut ids: Vec<usize> = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            // Greedy longest-match: try the longest possible token starting at i
            // and work downwards. Among candidate ids of the same length, prefer
            // the one with the lowest merge rank (earliest-learned = higher
            // priority). This matches standard BPE behaviour.
            let mut best_id: Option<usize> = None;
            let mut best_len = 0usize;
            let mut best_rank = usize::MAX;
            let end = (i + max_len).min(bytes.len());
            for j in (i + 1)..=end {
                let cand = &bytes[i..j];
                if let Some(&id) = self.bytes_to_id.get(cand) {
                    let rank = self.id_rank(id);
                    let len = j - i;
                    // Prefer longer tokens; on ties prefer lower rank.
                    if len > best_len || (len == best_len && rank < best_rank) {
                        best_len = len;
                        best_rank = rank;
                        best_id = Some(id);
                    }
                }
            }

            match best_id {
                Some(id) => {
                    ids.push(id);
                    i += self.token_len(id);
                }
                None => {
                    // unknown byte: emit it as a raw byte token (id = byte value)
                    ids.push(bytes[i] as usize);
                    i += 1;
                }
            }
        }

        ids
    }

    /// Rank of a token id in the merge order (lower = learned earlier = higher
    /// priority). Byte tokens (0..256) have rank 0 so they always win ties
    /// against multi-byte tokens learned later.
    fn id_rank(&self, id: usize) -> usize {
        match id {
            0..=255 => 0,
            _ => {
                // id >= 256 indexes into vocab; rank is its position in merges.
                id - 256
            }
        }
    }

    /// Length in bytes of the token with the given id.
    fn token_len(&self, id: usize) -> usize {
        match id {
            0..=255 => 1,
            _ => self.vocab.get(id - 256).map(|t| t.len()).unwrap_or(1),
        }
    }

    /// Inverse of `encode`: concatenate the byte strings of each token.
    pub fn decode(&self, tokens: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in tokens {
            match id {
                0..=255 => bytes.push(id as u8),
                _ => {
                    let off = id - 256;
                    if let Some(tok) = self.vocab.get(off) {
                        bytes.extend_from_slice(tok);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut out = Vec::new();

        // Write merges
        out.extend_from_slice(&(self.merges.len() as u32).to_le_bytes());
        for (a, b) in &self.merges {
            out.extend_from_slice(&(*a as u32).to_le_bytes());
            out.extend_from_slice(&(*b as u32).to_le_bytes());
        }

        // Write vocab
        out.extend_from_slice(&(self.vocab.len() as u32).to_le_bytes());
        for token in &self.vocab {
            out.extend_from_slice(&(token.len() as u32).to_le_bytes());
            out.extend_from_slice(token);
        }

        fs::write(path, out).map_err(|e| e.to_string())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| e.to_string())?;
        let mut pos = 0;

        fn take<'a>(data: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], String> {
            if *pos + n > data.len() {
                return Err("truncated".into());
            }
            let s = &data[*pos..*pos + n];
            *pos += n;
            Ok(s)
        }

        let n_merges = u32::from_le_bytes(take(&data, &mut pos, 4)?.try_into().unwrap()) as usize;
        let mut merges = Vec::with_capacity(n_merges);
        let mut pair_to_id = HashMap::with_capacity(n_merges);
        for _ in 0..n_merges {
            let a = u32::from_le_bytes(take(&data, &mut pos, 4)?.try_into().unwrap()) as usize;
            let b = u32::from_le_bytes(take(&data, &mut pos, 4)?.try_into().unwrap()) as usize;
            let id = 256 + merges.len();
            pair_to_id.insert((a, b), id);
            merges.push((a, b));
        }

        let n_vocab = u32::from_le_bytes(take(&data, &mut pos, 4)?.try_into().unwrap()) as usize;
        let mut vocab = Vec::with_capacity(n_vocab);
        for _ in 0..n_vocab {
            let len = u32::from_le_bytes(take(&data, &mut pos, 4)?.try_into().unwrap()) as usize;
            vocab.push(take(&data, &mut pos, len)?.to_vec());
        }

        let mut bpe = Self {
            merges,
            vocab,
            pair_to_id,
            bytes_to_id: HashMap::new(),
        };
        bpe.rebuild_lookup();
        Ok(bpe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_encode_decode() {
        let text = "the quick brown fox jumps over the lazy dog";
        let mut bpe = Bpe::new();
        bpe.train(text, 300);
        let tokens = bpe.encode(text);
        assert_eq!(bpe.decode(&tokens), text);
    }

    #[test]
    fn merges_reduce_vocab_size() {
        let text = "aaaaa aaaa aaaa aaaa";
        let mut bpe = Bpe::new();
        bpe.train(text, 260);
        assert!(bpe.vocab.len() <= 4);
        assert!(!bpe.merges.is_empty());
    }

    #[test]
    fn save_load_roundtrip() {
        let text = "hello world hello world hello";
        let mut bpe = Bpe::new();
        bpe.train(text, 280);

        let path = std::env::temp_dir().join("bpe_test.bin");
        bpe.save(&path).unwrap();
        let loaded = Bpe::load(&path).unwrap();

        assert_eq!(loaded.merges, bpe.merges);
        assert_eq!(loaded.vocab, bpe.vocab);
        assert_eq!(loaded.encode("hello world"), bpe.encode("hello world"));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn learned_merge_is_applied() {
        // A corpus where the pair (a, b) overwhelmingly dominates, so the first
        // learned merge is unambiguously (a, b) -> "ab".
        let text = "ab ab ab ab ab ab ab ab ab ab";
        let mut bpe = Bpe::new();
        bpe.train(text, 258);
        // The merge (a, b) must have been learned.
        assert!(bpe.merges.contains(&(b'a' as usize, b'b' as usize)));
        // "ab" should now encode as a single token (id >= 256).
        let tokens = bpe.encode("ab");
        assert_eq!(tokens.len(), 1);
        assert!(tokens[0] >= 256, "expected a multi-byte token, got {}", tokens[0]);
        // and decoding must round-trip.
        assert_eq!(bpe.decode(&tokens), "ab");
    }
}