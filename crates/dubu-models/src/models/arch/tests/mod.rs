mod common;
#[cfg(feature = "model-deepseek41")]
mod deepseek41;
#[cfg(feature = "model-ernie55")]
mod ernie55;
#[cfg(feature = "model-gemma4")]
mod gemma4;
#[cfg(feature = "model-hy4-flash")]
mod hy4_flash;
#[cfg(feature = "model-inkling2")]
mod inkling2;
#[cfg(feature = "model-ling3")]
mod ling3;
#[cfg(feature = "model-minimax-m3")]
mod minimax_m3;
#[cfg(feature = "model-nemochonk")]
mod nemochonk;
mod other;
#[cfg(feature = "model-qwen4")]
mod qwen4;

use common::GgufBuilder;
use common::Rng;
use common::TempGguf;
use common::argmax;
use common::assert_logits_close;
use common::gpu_device;
use common::make_raw_3d;
