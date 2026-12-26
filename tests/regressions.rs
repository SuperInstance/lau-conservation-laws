use lau_conservation_laws::crdt::{fleet_total, CrdtOp, SmartCRDT};
use lau_conservation_laws::finite_volume::{BoundaryCondition as B, FiniteVolumeScheme};
use lau_conservation_laws::noether::Symmetry;
use lau_conservation_laws::{Agent, AgentFleet, ConservationVerifier, NoetherPair};
use nalgebra::{DMatrix, DVector};

/// Small fixed-seed generator: uniform in [-1, 1).
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

fn rotation() -> NoetherPair {
    let g = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
    NoetherPair::new(Symmetry::new("rotation", g, "angular momentum"), 1e-9)
}

#[test]
fn rotation_charge_is_angular_momentum() {
    let pair = rotation();
    let mut r = Rng(1);
    for _ in 0..50 {
        let (x, y, px, py) = (r.f(), r.f(), r.f(), r.f());
        let state = DVector::from_vec(vec![x, y, px, py]);
        let lz = x * py - y * px;
        assert!((pair.symmetry.noether_charge(&state) - lz).abs() < 1e-12);
    }
    let a = DVector::from_vec(vec![1.0, 0.0, 0.0, 1.0]);
    assert!(!pair.verify_conservation(&a, &(&a * 100.0)));
    // A state of the wrong size shows nothing.
    let short = DVector::from_vec(vec![1.0, 0.0]);
    assert!(!pair.verify_conservation(&short, &short));
}

#[test]
fn replicas_of_one_node_converge_and_transfers_retry_safely() {
    let mut a = SmartCRDT::new("a", 10.0);
    let mut replica = a.clone();
    let op = |id: &str, d| CrdtOp {
        id: id.into(),
        charge_delta: d,
        timestamp: 1,
    };
    replica.apply_local(op("x", 5.0));
    a.merge(&replica);
    a.merge(&replica);
    assert_eq!(a.charge, 15.0);
    let mut b = SmartCRDT::new("b", 0.0);
    a.transfer(&mut b, 4.0, "t", 2).unwrap();
    a.transfer(&mut b, 4.0, "t", 3).unwrap();
    assert_eq!((a.charge, b.charge), (11.0, 4.0));
    assert!(a.transfer(&mut b, f64::NAN, "u", 4).is_err());
    let before = fleet_total(&[a.clone(), b.clone()]);
    b.merge(&a);
    assert_eq!(fleet_total(&[a, b]), before);
}

#[test]
fn fleet_refuses_bad_transfers_and_keeps_duplicates() {
    let mut f = AgentFleet::new(vec![Agent::new("a", 0.0), Agent::new("b", 0.0)]);
    assert!(f.transfer("a", "b", -100.0).is_err());
    assert!(f.transfer("a", "b", f64::NAN).is_err());
    assert!(f.transfer("a", "b", 1e-12).is_err());
    let f = AgentFleet::new(vec![Agent::new("a", 1.0), Agent::new("a", 2.0)]);
    assert!(f.is_conserved(1e-9));
    assert_eq!(f.total_charge(), 3.0);
}

/// Independent upwind step using ghost cells.
fn ghost_step(u: &[f64], c: f64, v: f64, bc: &B) -> Vec<f64> {
    let n = u.len();
    let (l, r) = match bc {
        B::Periodic => (u[n - 1], u[0]),
        B::Neumann => (u[0], u[n - 1]),
        B::Reflecting => (0.0, 0.0),
        B::Dirichlet(a, b) => (*a, *b),
    };
    let mut g = vec![l];
    g.extend_from_slice(u);
    g.push(r);
    let mut f: Vec<f64> = (0..=n)
        .map(|i| v * if v >= 0.0 { g[i] } else { g[i + 1] })
        .collect();
    if matches!(bc, B::Reflecting) {
        f[0] = 0.0;
        f[n] = 0.0;
    }
    (0..n).map(|i| u[i] - c * (f[i + 1] - f[i])).collect()
}

#[test]
fn finite_volume_matches_ghost_cells_and_matrix() {
    let mut r = Rng(2);
    for case in 0..200 {
        let n = 1 + case % 6;
        let u: Vec<f64> = (0..n).map(|_| r.f()).collect();
        let v = r.f();
        let bc = match case % 4 {
            0 => B::Periodic,
            1 => B::Neumann,
            2 => B::Reflecting,
            _ => B::Dirichlet(r.f(), r.f()),
        };
        let s = FiniteVolumeScheme::new(n, DVector::from_vec(u.clone()), 1.0, 0.5, bc.clone());
        let got = s.step(v);
        let want = ghost_step(&u, 0.5, v, &bc);
        for i in 0..n {
            assert!((got[i] - want[i]).abs() < 1e-12, "{bc:?} {n} {v}");
        }
        let zero = ghost_step(&vec![0.0; n], 0.5, v, &bc);
        let affine = s.flux_matrix(v) * DVector::from_vec(u) + DVector::from_vec(zero);
        assert!((affine - got).norm() < 1e-12);
    }
}

#[test]
fn finite_volume_empty_and_verifier_evidence() {
    let mut s = FiniteVolumeScheme::new(0, DVector::zeros(0), 1.0, 0.5, B::Periodic);
    s.evolve(1.0, 2);
    assert!(!ConservationVerifier::new("m", 1.0).verify().passed);
    let mut v = ConservationVerifier::new("m", 1e-9);
    for t in [1.0, 5.0, 1.0] {
        v.record(t);
    }
    assert!(!v.verify().passed);
    let mut v = ConservationVerifier::new("m", 1e-9);
    for t in [1.0, f64::NAN, 1.0] {
        v.record(t);
    }
    assert!(!v.verify().passed);
}

#[test]
fn zero_steps_is_not_evidence() {
    let mut s = FiniteVolumeScheme::new(2, DVector::zeros(2), 1.0, 0.5, B::Periodic);
    assert!(!ConservationVerifier::verify_fv_scheme(&mut s, 1.0, 0, 1e-9).passed);
    assert!(ConservationVerifier::verify_fv_scheme(&mut s, 1.0, 1, 1e-9).passed);
}
