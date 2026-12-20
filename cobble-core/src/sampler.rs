//! Token sampling. Milestone 1 is greedy-only; greedy also makes cross-backend
//! parity testable (identical token sequences instead of distributions).

/// Greedy argmax over a logits row. Ties resolve to the lowest index, matching
/// the behavior of the reference candle implementation.
pub fn greedy(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::greedy;

    #[test]
    fn argmax_basic() {
        assert_eq!(greedy(&[0.1, 4.0, -2.0, 4.0]), 1); // first max wins
        assert_eq!(greedy(&[-5.0, -1.0]), 1);
        assert_eq!(greedy(&[f32::NEG_INFINITY, -1e30]), 1);
    }
}
