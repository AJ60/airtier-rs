//! Pure-Rust `Quest` page-sparse KV index: tracks per-block, per-layer `(k_min, k_max)`
//! bounding boxes in `f16` (computed in the **pre-FWHT original domain** so it stays
//! maximally selective even when paired with `TurboQuant3`).
//!
//! For dense full-attention and MLA models (non-QSA), `select_top_k_pages` skips cold
//! DDR4 KV pages with **zero permanent token deletion**.

use half::f16;

/// Per-layer min/max bounding box for one `KvBlock`.
#[derive(Debug, Clone)]
pub struct QuestPageBounds {
    kv_dim: usize,
    k_min: Vec<f16>,
    k_max: Vec<f16>,
    initialized: Vec<bool>,
}

impl QuestPageBounds {
    pub fn new(n_layers: usize, kv_dim: usize) -> Self {
        Self {
            kv_dim,
            k_min: vec![f16::ZERO; n_layers * kv_dim],
            k_max: vec![f16::ZERO; n_layers * kv_dim],
            initialized: vec![false; n_layers],
        }
    }

    pub fn reset(&mut self) {
        self.initialized.fill(false);
    }

    /// Expand the bounding box for `layer` with a newly written **unrotated** key vector `k`.
    #[inline]
    pub fn observe(&mut self, layer: usize, k: &[f32]) {
        debug_assert_eq!(k.len(), self.kv_dim);
        let base = layer * self.kv_dim;
        if !self.initialized[layer] {
            for (i, &v) in k.iter().enumerate() {
                let h = f16::from_f32(v);
                self.k_min[base + i] = h;
                self.k_max[base + i] = h;
            }
            self.initialized[layer] = true;
        } else {
            for (i, &v) in k.iter().enumerate() {
                let lo = self.k_min[base + i].to_f32();
                let hi = self.k_max[base + i].to_f32();
                if v < lo {
                    self.k_min[base + i] = f16::from_f32(v);
                }
                if v > hi {
                    self.k_max[base + i] = f16::from_f32(v);
                }
            }
        }
    }

    /// Quest upper-bound attention score: `sum_i max(q_i * k_min_i, q_i * k_max_i)`.
    #[inline]
    pub fn upper_bound_score(&self, layer: usize, q: &[f32]) -> f32 {
        if !self.initialized[layer] {
            return f32::NEG_INFINITY;
        }
        let base = layer * self.kv_dim;
        let mut s = 0.0f32;
        for (i, &qi) in q.iter().enumerate() {
            let a = qi * self.k_min[base + i].to_f32();
            let b = qi * self.k_max[base + i].to_f32();
            s += a.max(b);
        }
        s
    }
}

/// Select sink pages (first `sink_start` + last `sink_recent`) plus the highest-scoring
/// middle pages using Quest upper bounds. Returns unique page indices in ascending order.
pub fn select_top_k_pages(
    pages: &[QuestPageBounds],
    layer: usize,
    q: &[f32],
    sink_start: usize,
    sink_recent: usize,
    top_k_middle: usize,
    out: &mut Vec<usize>,
) {
    out.clear();
    let n = pages.len();
    if n == 0 {
        return;
    }
    if n <= sink_start + sink_recent + top_k_middle {
        out.extend(0..n);
        return;
    }
    let mid_start = sink_start.min(n);
    let mid_end = n.saturating_sub(sink_recent).max(mid_start);
    out.extend(0..mid_start);
    let mut scored: Vec<(f32, usize)> = (mid_start..mid_end)
        .map(|i| (pages[i].upper_bound_score(layer, q), i))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, idx) in scored.iter().take(top_k_middle) {
        out.push(idx);
    }
    out.extend(mid_end..n);
    out.sort_unstable();
    out.dedup();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quest_selects_needle_page_deterministically() {
        let dim = 64usize;
        let mut pages: Vec<QuestPageBounds> = (0..32)
            .map(|_| QuestPageBounds::new(1, dim))
            .collect();
        for (p, bounds) in pages.iter_mut().enumerate() {
            let mut k = vec![0.05f32; dim];
            if p == 17 {
                k[12] = 12.0; // Needle key at page 17.
            }
            bounds.observe(0, &k);
        }
        let mut q = vec![0.0f32; dim];
        q[12] = 1.0;
        let mut selected = Vec::new();
        select_top_k_pages(&pages, 0, &q, 1, 2, 3, &mut selected);
        assert!(selected.contains(&0), "start sink missing");
        assert!(selected.contains(&17), "needle page 17 missed: {selected:?}");
        assert!(selected.contains(&30) && selected.contains(&31), "recent sinks missing");
        assert_eq!(selected.len(), 6);
    }
}
