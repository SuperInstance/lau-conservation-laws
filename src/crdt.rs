//! CRDT conservation: SmartCRDT merge as a conservative update.
//!
//! In a distributed system modeled by CRDTs, merge operations should preserve
//! invariants analogous to conservation laws. This module defines a SmartCRDT
//! whose merge operation conserves a "charge" quantity.

use serde::{Serialize, Deserialize};
use std::collections::{HashMap, HashSet};

/// A CRDT operation that carries a charge delta.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrdtOp {
    pub id: String,
    pub charge_delta: f64,
    pub timestamp: u64,
}

/// A SmartCRDT node that tracks local charge and applies merges conservatively.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmartCRDT {
    /// Unique node identifier.
    pub node_id: String,
    /// Current local charge value.
    pub charge: f64,
    /// Operation log (id → applied delta).
    pub log: HashMap<String, f64>,
    /// Last seen timestamp per node.
    pub last_seen: HashMap<String, u64>,
    /// Ids of the operations already counted in `charge`.
    #[serde(default)]
    pub applied: HashSet<String>,
}

impl SmartCRDT {
    pub fn new(node_id: &str, initial_charge: f64) -> Self {
        SmartCRDT {
            node_id: node_id.to_string(),
            charge: initial_charge,
            log: HashMap::new(),
            last_seen: HashMap::new(),
            applied: HashSet::new(),
        }
    }

    /// Apply an operation to this node's charge. Returns false, and changes
    /// nothing, if the id is already in the log or the delta is not finite.
    pub fn apply_local(&mut self, op: CrdtOp) -> bool {
        if self.log.contains_key(&op.id) || !(self.charge + op.charge_delta).is_finite() {
            return false;
        }
        self.charge += op.charge_delta;
        self.applied.insert(op.id.clone());
        self.log.insert(op.id, op.charge_delta);
        let seen = self.last_seen.entry(self.node_id.clone()).or_insert(0);
        *seen = (*seen).max(op.timestamp);
        true
    }

    /// Merge another state into this one.
    ///
    /// From a replica of the same node (same `node_id`, same starting charge),
    /// the operations not yet counted here are added to `charge`. From a
    /// different node, only its history is recorded: its operations already
    /// count in its own charge, so the fleet total does not change.
    pub fn merge(&mut self, other: &SmartCRDT) {
        for (id, &delta) in &other.log {
            self.log.entry(id.clone()).or_insert(delta);
        }
        if other.node_id == self.node_id {
            for id in &other.applied {
                if let Some(&delta) = other.log.get(id) {
                    if self.applied.insert(id.clone()) {
                        self.charge += delta;
                    }
                }
            }
        }
        for (node, &ts) in &other.last_seen {
            let seen = self.last_seen.entry(node.clone()).or_insert(0);
            *seen = (*seen).max(ts);
        }
    }

    /// Move charge from this node to `target` under one operation id.
    /// Repeating a completed transfer does nothing.
    pub fn transfer(
        &mut self,
        target: &mut SmartCRDT,
        amount: f64,
        op_id: &str,
        ts: u64,
    ) -> Result<(), String> {
        if !amount.is_finite()
            || amount < 0.0
            || !(self.charge - amount).is_finite()
            || !(target.charge + amount).is_finite()
        {
            return Err("amount must be finite and not negative".into());
        }
        let recv_id = format!("{op_id}_recv");
        match (self.log.get(op_id), target.log.get(&recv_id)) {
            (None, None) => {}
            (Some(&a), Some(&b)) if a == -amount && b == amount => return Ok(()),
            _ => return Err(format!("operation id {op_id} is already in use")),
        }
        let out = CrdtOp {
            id: op_id.to_string(),
            charge_delta: -amount,
            timestamp: ts,
        };
        let received = CrdtOp {
            id: recv_id,
            charge_delta: amount,
            timestamp: ts,
        };
        self.apply_local(out);
        target.apply_local(received);
        Ok(())
    }

    /// Total charge in this node.
    pub fn total_charge(&self) -> f64 {
        self.charge
    }
}

/// Compute total charge across a fleet of CRDT nodes.
pub fn fleet_total(nodes: &[SmartCRDT]) -> f64 {
    nodes.iter().map(|n| n.charge).sum()
}

/// Verify that a merge operation preserved total fleet charge.
pub fn verify_merge_conservation(before: &[SmartCRDT], after: &[SmartCRDT], tolerance: f64) -> bool {
    let total_before = fleet_total(before);
    let total_after = fleet_total(after);
    (total_before - total_after).abs() < tolerance
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crdt_create() {
        let crdt = SmartCRDT::new("node-1", 100.0);
        assert!((crdt.charge - 100.0).abs() < 1e-10);
    }

    #[test]
    fn test_crdt_local_op() {
        let mut crdt = SmartCRDT::new("node-1", 100.0);
        crdt.apply_local(CrdtOp {
            id: "op1".into(),
            charge_delta: 10.0,
            timestamp: 1,
        });
        assert!((crdt.charge - 110.0).abs() < 1e-10);
    }

    #[test]
    fn test_crdt_idempotent() {
        let mut crdt = SmartCRDT::new("node-1", 100.0);
        let op = CrdtOp {
            id: "op1".into(),
            charge_delta: 10.0,
            timestamp: 1,
        };
        crdt.apply_local(op.clone());
        crdt.apply_local(op.clone()); // duplicate — should be ignored
        assert!((crdt.charge - 110.0).abs() < 1e-10);
    }

    #[test]
    fn test_crdt_merge_syncs_log() {
        let mut a = SmartCRDT::new("a", 100.0);
        let mut b = SmartCRDT::new("b", 50.0);
        a.apply_local(CrdtOp { id: "op1".into(), charge_delta: 5.0, timestamp: 1 });
        b.merge(&a);
        assert!(b.log.contains_key("op1"));
    }

    #[test]
    fn test_transfer_conserves() {
        let mut a = SmartCRDT::new("a", 100.0);
        let mut b = SmartCRDT::new("b", 50.0);
        let before = a.charge + b.charge;
        a.transfer(&mut b, 30.0, "t1", 1).unwrap();
        let after = a.charge + b.charge;
        assert!((before - after).abs() < 1e-10);
        assert!((a.charge - 70.0).abs() < 1e-10);
        assert!((b.charge - 80.0).abs() < 1e-10);
    }

    #[test]
    fn test_fleet_total() {
        let nodes = vec![
            SmartCRDT::new("a", 100.0),
            SmartCRDT::new("b", 200.0),
            SmartCRDT::new("c", 300.0),
        ];
        assert!((fleet_total(&nodes) - 600.0).abs() < 1e-10);
    }

    #[test]
    fn test_verify_merge_conservation() {
        let before = vec![
            SmartCRDT::new("a", 100.0),
            SmartCRDT::new("b", 200.0),
        ];
        let mut after = before.clone();
        after[0].charge -= 50.0;
        after[1].charge += 50.0;
        assert!(verify_merge_conservation(&before, &after, 1e-10));
    }

    #[test]
    fn test_verify_merge_violation() {
        let before = vec![
            SmartCRDT::new("a", 100.0),
            SmartCRDT::new("b", 200.0),
        ];
        let mut after = before.clone();
        after[0].charge -= 50.0;
        after[1].charge += 40.0; // 10 lost
        assert!(!verify_merge_conservation(&before, &after, 1e-10));
    }
}
