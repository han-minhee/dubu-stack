mod architectures;
mod budget;
mod lora;
mod parity;

/// Serializes legacy tests that share test-level resources.
pub(super) static GUARD_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
