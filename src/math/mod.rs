pub mod matrix;
pub mod ramanujan;

pub use matrix::{Matrix, D, vec_dot, vec_norm, vec_add, vec_sub, vec_hadamard, vec_scale};
pub use ramanujan::RamanujanHolographicState;
