// DeepSeek V4.1 Flash, with routed experts in the formats listed in raw::ALL.
pub mod args;
pub mod chat;
pub mod experts;
pub use experts as maths;
pub mod eyes;
pub mod model;
pub mod plain;
pub mod raw;
pub mod table;
pub mod test;
pub mod whole;
pub mod engine {
    include!("../engine.rs");
    include!("graph.rs");
}
