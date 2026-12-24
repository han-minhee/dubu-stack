use std::collections::HashSet;
use std::path::Path;

use crate::core::{DType, ImatrixTable, dequantize_row};

use crate::gguf::reader::GgufFile;
use crate::gguf::types::{GgmlType, GgufError, Result};

/// GGUF imatrix reader (`*.in_sum2` + `*.counts` F32 tensors).
pub struct ImatrixFile;

impl ImatrixFile {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<ImatrixTable> {
        let gguf = GgufFile::open(path)?;
        let mut table = ImatrixTable::new();
        let mut seen = HashSet::new();

        for name in gguf.tensors.keys() {
            let Some(base) = name.strip_suffix(".in_sum2") else {
                continue;
            };
            if !seen.insert(base.to_string()) {
                continue;
            }
            let counts_name = format!("{base}.counts");
            let in_sum2 = read_tensor_as_f32(&gguf, name)?;
            let counts = read_tensor_as_f32(&gguf, &counts_name)?;
            table.insert(base, in_sum2, counts)?;
        }
        Ok(table)
    }
}

fn read_tensor_as_f32(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf.tensor_info(name)?;
    let bytes = gguf.tensor_bytes(name)?;
    let n_elem: usize = info
        .dims
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| GgufError::InvalidFormat(format!("imatrix tensor {name} dims overflow")))?;
    let dtype = match info.ggml_type {
        GgmlType::F32 => DType::F32,
        GgmlType::F16 => DType::F16,
        GgmlType::BF16 => DType::BF16,
        other => {
            return Err(GgufError::Unsupported(format!(
                "imatrix tensor {name} has unsupported dtype {other:?}"
            )));
        }
    };
    let mut out = vec![0.0f32; n_elem];
    dequantize_row(dtype, bytes, &mut out)?;
    Ok(out)
}
