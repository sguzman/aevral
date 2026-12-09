// Expose the standalone zero-fit model primitives to cargo test.
// No research data are read by this test target.
#[path = "../src/inflation/classical.rs"]
mod classical;
