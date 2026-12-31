//! # Conservation Laws in Discrete Systems
//!
//! Establishes that CUDAclaw's cell agents execute a finite-volume scheme by
//! establishing conservation laws across discrete systems: Noether's theorem,
//! CRDT merge as conservative updates, spectral conservation, and entropy
//! production tracking.

pub mod agent;
pub mod conservation;
pub mod crdt;
pub mod cudaclaw;
pub mod entropy;
pub mod finite_volume;
pub mod noether;
pub mod spectral;
pub mod verification;

pub use agent::{Agent, AgentConservation, AgentFleet};
pub use conservation::*;
pub use crdt::SmartCRDT as CrdtConservation;
pub use entropy::EntropyTracker;
pub use finite_volume::{FiniteVolumeScheme, Flux, Stencil};
pub use noether::NoetherPair;
pub use spectral::SpectralConservation;
pub use verification::ConservationVerifier;

#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;
