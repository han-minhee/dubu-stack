mod common;
mod deepseek41;
mod ernie55;
mod gemma4;
mod hy4_flash;
mod inkling2;
mod minimax_m3;
mod nemochonk;
mod other;
mod qwen4;

use common::GgufBuilder;
use common::Rng;
use common::TempGguf;
use common::argmax;
use common::assert_logits_close;
use common::gpu_device;
use common::make_raw_3d;
