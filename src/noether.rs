//! Noether's theorem: continuous symmetry → conserved quantity (discretized).
//!
//! In the continuous setting, Noether's theorem states that every differentiable symmetry
//! of the action of a physical system yields a conservation law. Here we discretize this:
//! each symmetry generator produces a discrete conserved quantity that should be preserved
//! up to numerical precision under the discrete evolution.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A continuous symmetry that generates a conserved quantity via Noether's theorem.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Symmetry {
    /// Name of the symmetry (e.g., "time translation", "rotation").
    pub name: String,
    /// Generator matrix G such that δQ = ε·G·Q for infinitesimal parameter ε.
    pub generator: DMatrix<f64>,
    /// The associated conserved quantity.
    pub conserved_quantity_name: String,
}

impl Symmetry {
    pub fn new(name: &str, generator: DMatrix<f64>, conserved_name: &str) -> Self {
        Symmetry {
            name: name.to_string(),
            generator,
            conserved_quantity_name: conserved_name.to_string(),
        }
    }

    /// Apply the symmetry transformation to a state vector.
    pub fn transform(&self, state: &DVector<f64>, epsilon: f64) -> DVector<f64> {
        let n = state.nrows();
        if self.generator.shape() != (n, n) {
            return DVector::from_element(n, f64::NAN);
        }
        state + self.generator.scale(epsilon) * state
    }

    /// Noether charge `J = p^T G q` for the point transformation `dq = eps G q`.
    ///
    /// `state` is `(q, p)` stacked: coordinates first, then their conjugate
    /// momenta, so its length is twice the size of `G`. For planar rotation
    /// this is the angular momentum `x p_y - y p_x`. Any other shape gives NaN.
    ///
    /// `J` is conserved only if the system's Lagrangian is invariant under the
    /// transformation. This crate does not check that.
    pub fn noether_charge(&self, state: &DVector<f64>) -> f64 {
        let n = self.generator.nrows();
        if self.generator.ncols() != n || state.nrows() != 2 * n {
            return f64::NAN;
        }
        let q = state.rows(0, n);
        let p = state.rows(n, n);
        p.dot(&(&self.generator * q))
    }

    /// Check if the generator is antisymmetric (as for angular momentum / rotations).
    pub fn is_antisymmetric(&self, tolerance: f64) -> bool {
        let diff = &self.generator + &self.generator.transpose();
        diff.norm() < tolerance
    }

    /// Check if the generator is symmetric (as for scaling / dilation).
    pub fn is_symmetric(&self, tolerance: f64) -> bool {
        let diff = &self.generator - &self.generator.transpose();
        diff.norm() < tolerance
    }
}

/// A Noether pair: symmetry ↔ conserved quantity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoetherPair {
    pub symmetry: Symmetry,
    pub tolerance: f64,
}

impl NoetherPair {
    pub fn new(symmetry: Symmetry, tolerance: f64) -> Self {
        NoetherPair {
            symmetry,
            tolerance,
        }
    }

    /// Verify that the Noether charge is conserved between two states.
    pub fn verify_conservation(
        &self,
        state_before: &DVector<f64>,
        state_after: &DVector<f64>,
    ) -> bool {
        let charge_before = self.symmetry.noether_charge(state_before);
        let charge_after = self.symmetry.noether_charge(state_after);
        (charge_before - charge_after).abs() < self.tolerance
    }

    /// Compute conservation error.
    pub fn conservation_error(
        &self,
        state_before: &DVector<f64>,
        state_after: &DVector<f64>,
    ) -> f64 {
        let charge_before = self.symmetry.noether_charge(state_before);
        let charge_after = self.symmetry.noether_charge(state_after);
        (charge_before - charge_after).abs()
    }
}

/// Discretize a continuous symmetry into a finite set of transformations.
pub fn discretize_symmetry(symmetry: &Symmetry, n_steps: usize) -> Vec<DMatrix<f64>> {
    let epsilon = 2.0 * std::f64::consts::PI / n_steps as f64;
    let n = symmetry.generator.nrows();
    let size = n.saturating_mul(n).saturating_mul(n_steps);
    if symmetry.generator.ncols() != n || size > 1 << 22 {
        return Vec::new();
    }
    (0..n_steps)
        .map(|k| {
            let angle = epsilon * k as f64;
            // First-order approximation: I + angle * G
            symmetry.generator.scale(angle).exp()
        })
        .collect()
}

/// The planar symmetry that a linear generator can express: rotation, whose
/// charge is angular momentum. State is `(x, y, p_x, p_y)`.
///
/// Translation is not linear in `q`, and energy (time translation) does not
/// come from a map of `q`, so neither is offered here.
pub fn standard_2d_noether_pairs(tolerance: f64) -> Vec<NoetherPair> {
    let generator = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
    vec![NoetherPair::new(
        Symmetry::new("rotation", generator, "angular momentum"),
        tolerance,
    )]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_symmetry_transform() {
        let gen = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
        let sym = Symmetry::new("rotation", gen, "angular momentum");
        let state = DVector::from_vec(vec![1.0, 0.0]);
        let transformed = sym.transform(&state, 0.1);
        // Should be approximately (1.0, 0.1)
        assert!((transformed[0] - 1.0).abs() < 1e-10);
        assert!((transformed[1] - 0.1).abs() < 1e-10);
    }

    #[test]
    fn test_noether_charge_antisymmetric() {
        let gen = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
        let sym = Symmetry::new("rotation", gen, "L");
        // (q, p) = (3, 4, 1, 2): x p_y - y p_x = 3*2 - 4*1 = 2
        let state = DVector::from_vec(vec![3.0, 4.0, 1.0, 2.0]);
        assert!((sym.noether_charge(&state) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_is_antisymmetric() {
        let gen = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
        let sym = Symmetry::new("rotation", gen, "L");
        assert!(sym.is_antisymmetric(1e-10));
        assert!(!sym.is_symmetric(1e-10));
    }

    #[test]
    fn test_is_symmetric() {
        let gen = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let sym = Symmetry::new("identity", gen, "charge");
        assert!(sym.is_symmetric(1e-10));
    }

    #[test]
    fn test_noether_pair_conservation() {
        let gen = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 0.0]);
        let sym = Symmetry::new("scaling", gen, "charge");
        let pair = NoetherPair::new(sym, 1e-8);

        let state = DVector::from_vec(vec![2.0, 3.0, 1.0, 1.0]);
        // Same state should be trivially conserved
        assert!(pair.verify_conservation(&state, &state));
    }

    #[test]
    fn test_noether_pair_error() {
        let gen = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 0.0]);
        let sym = Symmetry::new("test", gen, "charge");
        let pair = NoetherPair::new(sym, 1e-8);

        let before = DVector::from_vec(vec![2.0, 3.0, 1.0, 1.0]);
        let after = DVector::from_vec(vec![2.1, 3.0, 1.0, 1.0]);
        let error = pair.conservation_error(&before, &after);
        assert!(error > 0.0);
    }

    #[test]
    fn test_discretize_symmetry() {
        let gen = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
        let sym = Symmetry::new("rotation", gen, "L");
        let discretized = discretize_symmetry(&sym, 8);
        assert_eq!(discretized.len(), 8);
        // Each should be 2x2
        for m in &discretized {
            assert_eq!(m.nrows(), 2);
            assert_eq!(m.ncols(), 2);
        }
    }

    #[test]
    fn test_standard_2d_noether_pairs() {
        let pairs = standard_2d_noether_pairs(1e-10);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].symmetry.name, "rotation");
    }

    #[test]
    fn test_rotation_preserves_noether_charge() {
        // Rotating q and p together keeps the angular momentum.
        let pair = &standard_2d_noether_pairs(1e-8)[0];
        let (c, t) = (0.1f64.cos(), 0.1f64.sin());
        let state = DVector::from_vec(vec![1.0, 0.0, 0.5, 2.0]);
        let rotated = DVector::from_vec(vec![c, t, 0.5 * c - 2.0 * t, 0.5 * t + 2.0 * c]);
        assert!(pair.conservation_error(&state, &rotated) < 1e-12);
    }
}
