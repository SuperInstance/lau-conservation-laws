# Changelog

## 0.2.0

Breaking.

- `noether_charge` is now `p^T G q` for a state `(q, p)`. It was zero for every
  antisymmetric generator, so every such check passed.
- `standard_2d_noether_pairs` returns rotation only.
- Reflecting boundaries have no wall flux; Dirichlet values are used.
- `SmartCRDT::transfer` returns a `Result` and runs once per operation id;
  replicas of one node converge on merge; new field `applied`.
- `AgentFleet::transfer` refuses negative and non-finite amounts.
- A verifier with fewer than two readings does not pass, and every reading counts.
- Empty or non-finite input no longer passes a check or panics.
- `Agent` and `AgentFleet` are exported at the crate root.
