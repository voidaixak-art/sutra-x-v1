/// VYOUM v3 LRM — Tokenizer
///
/// BPE (Byte Pair Encoding) tokenizer compatible with Karpathy's tokenizer.bin format.
/// Converts text to token IDs and back.

use std::fs::File;
use std::io::{BufReader, Read};

/// A simple BPE tokenizer that loads from Karpathy's tokenizer.bin format
pub struct Tokenizer {
    /// Token vocabulary: index -> string piece
    pub vocab: Vec<String>,
    /// Token scores (for BPE merging priority)
    pub vocab_scores: Vec<f32>,
    /// Vocabulary size
    pub vocab_size: usize,
    /// Maximum token length (optimization hint)
    #[allow(dead_code)]
    max_token_length: usize,
}

impl Tokenizer {
    /// Load tokenizer from a .bin file
    /// Format: max_token_len (i32), then for each token: score (f32) + len (i32) + bytes
    pub fn from_file(path: &str, vocab_size: usize) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);

        let mut buf4 = [0u8; 4];
        reader.read_exact(&mut buf4)?;
        let max_token_length = i32::from_le_bytes(buf4) as usize;

        let mut vocab = Vec::with_capacity(vocab_size);
        let mut vocab_scores = Vec::with_capacity(vocab_size);

        for _ in 0..vocab_size {
            reader.read_exact(&mut buf4)?;
            let score = f32::from_le_bytes(buf4);

            reader.read_exact(&mut buf4)?;
            let len = i32::from_le_bytes(buf4) as usize;

            let mut bytes = vec![0u8; len];
            reader.read_exact(&mut bytes)?;
            let token_str = String::from_utf8_lossy(&bytes).to_string();
            vocab_scores.push(score);
            vocab.push(token_str);
        }

        Ok(Tokenizer {
            vocab,
            vocab_scores,
            vocab_size,
            max_token_length,
        })
    }

    /// Look up the token ID for a given string piece
    fn str_lookup(&self, s: &str) -> Option<usize> {
        self.vocab.iter().position(|v| v == s)
    }

    /// Encode a string into a sequence of token IDs using BPE
    pub fn encode(&self, text: &str, bos: bool, eos: bool) -> Vec<u32> {
        let mut tokens: Vec<u32> = Vec::new();

        // Optionally prepend BOS (Beginning of Sentence) token (ID=1)
        if bos {
            tokens.push(1);
        }

        // First, encode each character (or byte) as individual tokens
        // Special handling: if text starts with a space, look up the space-prefixed version
        if !text.is_empty() {
            // Try to find the space-prefixed first char token (SentencePiece convention)
            let first_char = &text[..text.chars().next().unwrap().len_utf8()];
            let dummy_prefix = format!(" {}", first_char);
            if let Some(id) = self.str_lookup(&dummy_prefix) {
                tokens.push(id as u32);
            } else if let Some(id) = self.str_lookup(first_char) {
                tokens.push(id as u32);
            }
        }

        // Add remaining characters
        for ch in text.chars().skip(1) {
            let s = ch.to_string();
            if let Some(id) = self.str_lookup(&s) {
                tokens.push(id as u32);
            }
        }

        // Now repeatedly merge the best pair (BPE algorithm)
        loop {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_id: usize = 0;
            let mut best_idx: usize = 0;
            let mut found = false;

            for i in 0..(tokens.len().saturating_sub(1)) {
                // Build the merged string of tokens[i] + tokens[i+1]
                let merged = format!(
                    "{}{}",
                    self.vocab[tokens[i] as usize],
                    self.vocab[tokens[i + 1] as usize]
                );
                if let Some(id) = self.str_lookup(&merged) {
                    if self.vocab_scores[id] > best_score {
                        best_score = self.vocab_scores[id];
                        best_id = id;
                        best_idx = i;
                        found = true;
                    }
                }
            }

            if !found {
                break; // No more merges possible
            }

            // Merge: replace tokens[best_idx] with merged token, remove tokens[best_idx+1]
            tokens[best_idx] = best_id as u32;
            tokens.remove(best_idx + 1);
        }

        // Optionally append EOS (End of Sentence) token (ID=2)
        if eos {
            tokens.push(2);
        }

        tokens
    }

    /// Decode a single token ID back to a string piece
    pub fn decode(&self, prev_token: u32, token: u32) -> String {
        let piece = &self.vocab[token as usize];
        // Following BOS (token 1), strip the leading space if present
        if prev_token == 1 && piece.starts_with(' ') {
            piece[1..].to_string()
        } else {
            // Handle raw byte tokens like <0x0A> (newline)
            if piece.starts_with("<0x") && piece.ends_with('>') && piece.len() == 6 {
                if let Ok(byte_val) = u8::from_str_radix(&piece[3..5], 16) {
                    return String::from(byte_val as char);
                }
            }
            piece.clone()
        }
    }
}
