mod architectures;
mod budget;
mod lora;
mod parity;

/// Serializes tests that mutate process-global quantization guard flags.
pub(super) static GUARD_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
