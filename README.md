# lau-conservation-laws

**Conservation laws in discrete systems — Noether's theorem, finite-volume schemes, and CRDT conservation for agent fleets.**

A small special case of each. "Noether" means the charge `p^T G q` of a linear point symmetry, compared between two states; nothing here proves that a system has that symmetry. Finite volume is first-order upwind in one dimension with a constant velocity.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Rust · `nalgebra` + `serde`

---

## What This Does

This crate checks, at run time, whether quantities are conserved as autonomous agents move through state space — the same kind of bookkeeping as energy, momentum, and charge in physics. It provides:

1. **Noether's theorem, discretized** — compute the charge of a linear symmetry and compare it between states
2. **Finite-volume schemes** — conservative numerical flux on 1-D grids with periodic boundaries
3. **CRDT merge conservation** — distributed CRDT operations that preserve a system-wide "charge" invariant
4. **Spectral (Parseval) conservation** — L²-norm tracking across physical and Fourier space
5. **Entropy production** — second-law compliance checking for discrete systems
6. **Agent fleet charge tracking** — transfer charge between agents and verify the total is invariant
7. **CUDAclaw cell grids** — finite-volume cell agents with upwind flux and conservation verification (CPU: the stepper is a plain loop over the grid)

## Key Idea

A continuous symmetry of a Lagrangian gives a conserved quantity. You supply the symmetry and the states; the crate computes the charge and tells you whether it stayed the same. It cannot tell you that it always will.

For agent fleets, the conserved quantity is *charge*: an abstract resource that can be created (fleet initialization), transferred (agent-to-agent), but not created or destroyed by a transfer. Merging the history of another node respects this: the total system charge does not change.

## Install

```toml
[dependencies]
nalgebra = "0.33"
lau-conservation-laws = { git = "https://github.com/SuperInstance/lau-conservation-laws" }
```

Or clone and build locally:

```bash
git clone https://github.com/SuperInstance/lau-conservation-laws.git
cd lau-conservation-laws
cargo build
cargo test
```

## Quick Start

### Noether Conservation Check

```rust
use lau_conservation_laws::NoetherPair;
use nalgebra::{DVector, DMatrix};

// Rotation symmetry → angular momentum conservation
// Rotation of two planes: state is (q, p), four coordinates then four momenta.
let n = 4;
let mut generator = DMatrix::zeros(n, n);
generator[(0,1)] = -1.0; generator[(1,0)] = 1.0;
generator[(2,3)] = -1.0; generator[(3,2)] = 1.0;

let symmetry = lau_conservation_laws::noether::Symmetry::new(
    "rotation",
    generator,
    "angular_momentum",
);

let pair = NoetherPair::new(symmetry, 1e-10);

let state_before = DVector::from_vec(vec![1.0, 0.0, 0.0, 1.0,  0.0, 2.0, 1.0, 0.0]);
let state_after  = DVector::from_vec(vec![0.0, 1.0, -1.0, 0.0, -2.0, 0.0, 0.0, 1.0]);

assert!(pair.verify_conservation(&state_before, &state_after));
```

### Agent Fleet Charge Transfer

```rust
use lau_conservation_laws::{Agent, AgentFleet};

let mut fleet = AgentFleet::new(vec![
    Agent::new("alice", 100.0),
    Agent::new("bob",   50.0),
]);
assert_eq!(fleet.total_charge(), 150.0);

fleet.transfer("alice", "bob", 25.0).unwrap();
assert_eq!(fleet.total_charge(), 150.0); // conserved!
assert!(fleet.is_conserved(1e-10));
```

### CUDAclaw Cell Grid (1-D FV)

```rust
use lau_conservation_laws::cudaclaw::CellGrid;

let initial = vec![1.0, 2.0, 3.0, 4.0];
let mut grid = CellGrid::new_1d(4, 0.1, &initial);
let total_0 = grid.total();

for _ in 0..100 {
    grid.step_periodic(1.0, 0.01);
}
assert!(grid.check_conservation(total_0, 1e-10));
```

## API Reference

| Module | Key Types | Purpose |
|--------|-----------|---------|
| `conservation` | `ConservedQuantity` (Scalar/Vector/Tensor) | Algebra of conserved quantities |
| `noether` | `Symmetry`, `NoetherPair` | Discretized Noether's theorem |
| `finite_volume` | `FiniteVolumeScheme`, `Stencil`, `Flux` | 1-D upwind finite volume |
| `verification` | `ConservationVerifier`, `VerificationResult` | Multi-step conservation tracking |
| `crdt` | `SmartCRDT`, `CrdtOp` | Node charges, transfers and history |
| `spectral` | `SpectralConservation` | Parseval / L² norm conservation |
| `agent` | `Agent`, `AgentFleet` | Charge-conserving agent transfers |
| `entropy` | `EntropyTracker` | Shannon/Boltzmann entropy, second-law checks |
| `cudaclaw` | `CellAgent`, `CellGrid` | Cell agents with upwind flux (CPU) |

All types derive `Serialize`/`Deserialize` and `Clone`.

## How It Works

### 1. Conserved Quantity Algebra

`ConservedQuantity` is an enum over `Scalar(f64)`, `Vector(DVector<f64>)`, and `Tensor(DMatrix<f64>)`. Every operation (add, sub, scale) preserves the variant shape. The `total()` method gives the single scalar invariant.

### 2. Noether's Theorem

For a state **(q, p)** (coordinates then momenta) and a symmetry generator matrix **G** acting by δq = εGq, the Noether charge is:

```text
J = pᵀ G q
```

The `NoetherPair` stores a `Symmetry` (name + generator + conserved quantity name) and a tolerance. `verify_conservation(before, after)` computes J at both states and checks |ΔJ| < ε.

### 3. Finite-Volume Scheme

A 1-D grid of N cells. Boundaries are periodic, reflecting (no flux through the walls), Neumann (open, zero gradient) or Dirichlet (given values outside); only the first two keep the total in general. Each cell also has a 3-point `Stencil`. The upwind flux at face i is:

```text
F_{i+½} = v · Q_i    if v ≥ 0
         = v · Q_{i+1} if v < 0
```

Conservative update:

```text
Q_i^{n+1} = Q_i^n − (Δt/Δx)(F_{i+½} − F_{i−½})
```

Summing over all cells, the inner fluxes telescope away. With periodic or reflecting boundaries the total is kept, up to rounding. The scheme is stable only for |v|Δt/Δx ≤ 1; that is not checked.

### 4. CRDT Conservation

Each `SmartCRDT` node has a local `charge` and an operation log. `apply_local()` adds charge (and so changes the fleet total); `transfer()` moves charge between nodes once per operation id; `merge()` records another node's history without changing the fleet total. Merging two replicas of the *same* node (same id and starting charge) brings their charges together without double-counting.

### 5. Spectral Conservation

Parseval's theorem: ‖f̂‖₂ = ‖f‖₂. The `SpectralConservation` tracker records both physical-space and spectral-space L² norms and checks that they agree; use a unitary transform (scaled by 1/√N), since no transform is done here. For linear PDEs with constant coefficients, spectral methods exactly preserve L².

### 6. Entropy Tracking

`EntropyTracker` records Shannon or Boltzmann entropy (in nats, k_B = 1) at each step. The second law requires non-decrease: `S(t₂) ≥ S(t₁)` for all t₂ > t₁. The `is_non_decreasing()` method checks this over the recorded history.

## The Math

### Noether's Theorem (Classical → Discrete)

In the continuous setting, for a Lagrangian system with action S = ∫ L(q, q̇, t) dt, every continuous symmetry δq = ε·G·q produces a conserved current:

```text
J = ∂L/∂q̇ · δq = p · G · q
```

Discretized: the generator G becomes a matrix, q and p become vectors, and J = pᵀGq. Conservation is checked to within numerical tolerance ε at each step.

### Finite-Volume Conservation

The fundamental theorem of conservation laws: ∂ₜu + ∇·F(u) = 0 integrated over a cell Ωᵢ gives:

```text
d/dt ∫_{Ωᵢ} u dx = −∮_{∂Ωᵢ} F·n dS
```

Discretized: Qᵢⁿ⁺¹ = Qᵢⁿ − (Δt/Δx)(Fᵢ₊½ − Fᵢ₋½). Summing over all cells, the flux terms telescope. With periodic boundaries, the total Σᵢ Qᵢ is exactly conserved.

### CRDT Merge Invariant

For a fleet of N CRDT nodes, the system charge C = Σₙ chargeₙ is invariant under:
- **Local apply**: chargeₙ ← chargeₙ + δ (C increases by δ)
- **Merge** with another node: history only (ΔC = 0)
- **Transfer**: chargeₐ − δ, chargeᵦ + δ (ΔC = 0)

### Parseval's Theorem

For discrete Fourier transform F̂[k] = Σₙ f[n]e^{-2πikn/N}:

```text
Σₖ |F̂[k]|² = N · Σₙ |f[n]|²
```

Spectral methods for linear PDEs preserve this exactly (each Fourier mode evolves independently with |growth| = 1).

## Version history

See CHANGELOG.md and crates.io.

## License

MIT
