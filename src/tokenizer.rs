//! Byte-level tokenizer: vocab = 256, every byte is a token.
//! Simple, lossless, and needs no training.

pub const VOCAB: usize = 256;

pub fn encode(text: &str) -> Vec<usize> {
    text.as_bytes().iter().map(|&b| b as usize).collect()
}

pub fn decode(tokens: &[usize]) -> String {
    let bytes: Vec<u8> = tokens.iter().map(|&t| t as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}
