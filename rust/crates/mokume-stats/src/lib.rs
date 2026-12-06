//! Statistical post-processing for mokume: differential expression
//! ([`de`]) and batch correction ([`batch`]).
//!
//! The numerical method implementations live per file under `de/` and `batch/`.
//! Public APIs are defined when the first method lands, not speculatively ahead
//! of a caller.

pub mod batch;
pub mod de;
