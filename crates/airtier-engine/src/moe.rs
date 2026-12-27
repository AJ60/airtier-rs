/// Sparse Mixture-of-Experts (MoE) top-k router selection and softmax normalization.
///
/// Used by `TransformerEngine` alongside `airtier-tier::SlruExpertCache` so only the active
/// experts per token are dispatched and cached in VRAM.
pub fn select_top_k_experts(router_logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    let k = top_k.min(router_logits.len());
    if k == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<(usize, f32)> = router_logits.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(k);

    let max_l = ranked[0].1;
    let mut sum = 0.0f32;
    for (_, score) in &mut ranked {
        *score = (*score - max_l).exp();
        sum += *score;
    }
    if sum > 0.0 {
        for (_, score) in &mut ranked {
            *score /= sum;
        }
    }
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_top_k_and_normalizes_weights() {
        let logits = [0.2f32, 2.5, -1.0, 1.8, 0.5];
        let picked = select_top_k_experts(&logits, 2);
        assert_eq!(picked.len(), 2);
        assert_eq!(picked[0].0, 1);
        assert_eq!(picked[1].0, 3);
        let sum: f32 = picked.iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(picked[0].1 > picked[1].1);
    }
}
