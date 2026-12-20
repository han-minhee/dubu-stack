//! Owned, contiguous, little-endian tensor interchange type.
//!
//! `TensorData` is the only tensor representation that crosses a backend
//! boundary. It is intentionally a plain bag of bytes: in Phase 2 the same
//! struct (shape + dtype + bytes) becomes the QUIC wire payload between nodes,
//! so no framework tensor type may leak through the `Backend` trait.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DType {
    F32,
    F16,
    U32,
    I64,
}

impl DType {
    pub fn size_in_bytes(&self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 => 2,
            DType::U32 => 4,
            DType::I64 => 8,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TensorError {
    #[error("data length {got} does not match shape {shape:?} x {dtype:?} = {want} bytes")]
    LengthMismatch {
        shape: Vec<usize>,
        dtype: DType,
        want: usize,
        got: usize,
    },
    #[error("dtype mismatch: expected {expected:?}, tensor is {actual:?}")]
    DTypeMismatch { expected: DType, actual: DType },
    #[error("shape mismatch: expected {expected:?}, tensor is {actual:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
}

/// Owned, contiguous, little-endian tensor.
///
/// Invariant (checked at construction): `data.len() == num_elements * dtype size`.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorData {
    shape: Vec<usize>,
    dtype: DType,
    data: Vec<u8>,
}

impl TensorData {
    pub fn new(shape: Vec<usize>, dtype: DType, data: Vec<u8>) -> Result<Self, TensorError> {
        let want = shape.iter().product::<usize>() * dtype.size_in_bytes();
        if data.len() != want {
            return Err(TensorError::LengthMismatch {
                shape,
                dtype,
                want,
                got: data.len(),
            });
        }
        Ok(Self { shape, dtype, data })
    }

    pub fn from_f32(shape: Vec<usize>, values: &[f32]) -> Result<Self, TensorError> {
        let mut data = Vec::with_capacity(values.len() * 4);
        for v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Self::new(shape, DType::F32, data)
    }

    pub fn zeros(shape: Vec<usize>, dtype: DType) -> Self {
        let len = shape.iter().product::<usize>() * dtype.size_in_bytes();
        Self {
            shape,
            dtype,
            data: vec![0u8; len],
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    pub fn into_data(self) -> Vec<u8> {
        self.data
    }

    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Decode as f32 values (copies; the byte buffer has no alignment guarantee).
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, TensorError> {
        if self.dtype != DType::F32 {
            return Err(TensorError::DTypeMismatch {
                expected: DType::F32,
                actual: self.dtype,
            });
        }
        Ok(self
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Slice of the last `n` positions along axis 1 of a `[1, seq, hidden]` tensor.
    /// Used by the scheduler to feed only the final position(s) to the LM head.
    pub fn last_positions(&self, n: usize) -> Result<TensorData, TensorError> {
        if self.shape.len() != 3 || self.shape[0] != 1 || self.shape[1] < n {
            return Err(TensorError::ShapeMismatch {
                expected: vec![1, n, 0],
                actual: self.shape.clone(),
            });
        }
        let hidden = self.shape[2];
        let row_bytes = hidden * self.dtype.size_in_bytes();
        let start = (self.shape[1] - n) * row_bytes;
        Ok(TensorData {
            shape: vec![1, n, hidden],
            dtype: self.dtype,
            data: self.data[start..].to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_round_trip() {
        let values = vec![1.0f32, -2.5, 3.25, f32::MIN_POSITIVE, 0.0, -0.0];
        let t = TensorData::from_f32(vec![2, 3], &values).unwrap();
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(t.to_f32_vec().unwrap(), values);
    }

    #[test]
    fn length_validation() {
        assert!(TensorData::new(vec![2, 2], DType::F32, vec![0u8; 15]).is_err());
        assert!(TensorData::new(vec![2, 2], DType::F32, vec![0u8; 16]).is_ok());
    }

    #[test]
    fn last_positions_slices_seq_axis() {
        // [1, 3, 2] tensor, rows [0,1], [2,3], [4,5]
        let t = TensorData::from_f32(vec![1, 3, 2], &[0., 1., 2., 3., 4., 5.]).unwrap();
        let last = t.last_positions(1).unwrap();
        assert_eq!(last.shape(), &[1, 1, 2]);
        assert_eq!(last.to_f32_vec().unwrap(), vec![4., 5.]);
        let last2 = t.last_positions(2).unwrap();
        assert_eq!(last2.to_f32_vec().unwrap(), vec![2., 3., 4., 5.]);
    }
}
