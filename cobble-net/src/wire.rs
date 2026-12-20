//! Binary codec for `TensorData`, and the framing that carries a control
//! message plus an optional tensor payload.
//!
//! Tensor bytes deliberately bypass serde: activations are the hot path (one
//! round trip per decode step) and `postcard` would length-prefix and re-copy
//! the payload for no benefit. The control header is postcard; the tensor is
//! appended raw after it.
//!
//! Frame layout (all integers little-endian):
//!
//! ```text
//! u32  header_len
//! u8[] header            postcard-encoded control message
//! u8   has_tensor        0 or 1
//! -- when has_tensor == 1 --
//! u8   dtype tag
//! u8   rank
//! u32[rank] dims
//! u32  byte_len
//! u8[] data
//! ```

use cobble_core::{DType, TensorData};

use crate::WireError;

const TAG_F32: u8 = 0;
const TAG_F16: u8 = 1;
const TAG_U32: u8 = 2;
const TAG_I64: u8 = 3;

/// Refuse absurd allocations from a hostile or desynchronized peer. The largest
/// legitimate frame is a prefill activation: seq x hidden x 4B, far under this.
pub const MAX_FRAME_BYTES: usize = 512 * 1024 * 1024;
const MAX_RANK: u8 = 8;

fn dtype_tag(dtype: DType) -> u8 {
    match dtype {
        DType::F32 => TAG_F32,
        DType::F16 => TAG_F16,
        DType::U32 => TAG_U32,
        DType::I64 => TAG_I64,
    }
}

fn dtype_from_tag(tag: u8) -> Result<DType, WireError> {
    match tag {
        TAG_F32 => Ok(DType::F32),
        TAG_F16 => Ok(DType::F16),
        TAG_U32 => Ok(DType::U32),
        TAG_I64 => Ok(DType::I64),
        other => Err(WireError::UnknownDType(other)),
    }
}

/// Append a tensor's wire encoding to `out`.
pub fn encode_tensor(t: &TensorData, out: &mut Vec<u8>) -> Result<(), WireError> {
    let rank = t.shape().len();
    if rank > MAX_RANK as usize {
        return Err(WireError::RankTooLarge(rank));
    }
    out.push(dtype_tag(t.dtype()));
    out.push(rank as u8);
    for &d in t.shape() {
        let d: u32 = d.try_into().map_err(|_| WireError::DimTooLarge(d))?;
        out.extend_from_slice(&d.to_le_bytes());
    }
    let len: u32 = t
        .data()
        .len()
        .try_into()
        .map_err(|_| WireError::FrameTooLarge(t.data().len()))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(t.data());
    Ok(())
}

/// Decode a tensor from the front of `buf`, returning it and the rest.
pub fn decode_tensor(buf: &[u8]) -> Result<(TensorData, &[u8]), WireError> {
    let (&tag, rest) = buf.split_first().ok_or(WireError::Truncated)?;
    let dtype = dtype_from_tag(tag)?;
    let (&rank, mut rest) = rest.split_first().ok_or(WireError::Truncated)?;
    if rank > MAX_RANK {
        return Err(WireError::RankTooLarge(rank as usize));
    }
    let mut shape = Vec::with_capacity(rank as usize);
    for _ in 0..rank {
        let (head, tail) = split_at(rest, 4)?;
        shape.push(u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize);
        rest = tail;
    }
    let (head, rest) = split_at(rest, 4)?;
    let len = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(WireError::FrameTooLarge(len));
    }
    let (data, rest) = split_at(rest, len)?;
    // `TensorData::new` re-checks that len matches shape x dtype, so a peer
    // cannot induce an inconsistent tensor.
    let t = TensorData::new(shape, dtype, data.to_vec())?;
    Ok((t, rest))
}

fn split_at(buf: &[u8], n: usize) -> Result<(&[u8], &[u8]), WireError> {
    if buf.len() < n {
        return Err(WireError::Truncated);
    }
    Ok(buf.split_at(n))
}

/// Encode a postcard-serializable control message plus an optional tensor into
/// one length-delimited frame body (the outer `u32` length is added by the
/// transport, which owns the stream).
pub fn encode_frame<M: serde::Serialize>(
    msg: &M,
    tensor: Option<&TensorData>,
) -> Result<Vec<u8>, WireError> {
    let header = postcard::to_stdvec(msg)?;
    let mut out = Vec::with_capacity(
        8 + header.len() + tensor.map_or(0, |t| t.data().len() + 4 * t.shape().len() + 10),
    );
    let hlen: u32 = header
        .len()
        .try_into()
        .map_err(|_| WireError::FrameTooLarge(header.len()))?;
    out.extend_from_slice(&hlen.to_le_bytes());
    out.extend_from_slice(&header);
    match tensor {
        Some(t) => {
            out.push(1);
            encode_tensor(t, &mut out)?;
        }
        None => out.push(0),
    }
    Ok(out)
}

/// Inverse of [`encode_frame`].
pub fn decode_frame<M: serde::de::DeserializeOwned>(
    buf: &[u8],
) -> Result<(M, Option<TensorData>), WireError> {
    let (head, rest) = split_at(buf, 4)?;
    let hlen = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
    let (header, rest) = split_at(rest, hlen)?;
    let msg: M = postcard::from_bytes(header)?;
    let (&has_tensor, rest) = rest.split_first().ok_or(WireError::Truncated)?;
    match has_tensor {
        0 => Ok((msg, None)),
        1 => {
            let (t, _) = decode_tensor(rest)?;
            Ok((msg, Some(t)))
        }
        other => Err(WireError::BadTensorFlag(other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(t: &TensorData) {
        let mut buf = Vec::new();
        encode_tensor(t, &mut buf).unwrap();
        let (got, rest) = decode_tensor(&buf).unwrap();
        assert!(rest.is_empty());
        assert_eq!(&got, t);
    }

    #[test]
    fn tensor_round_trip_all_dtypes() {
        roundtrip(
            &TensorData::from_f32(vec![1, 3, 2], &[0., 1., -2.5, 3.25, 1e-30, f32::MAX]).unwrap(),
        );
        for dtype in [DType::F32, DType::F16, DType::U32, DType::I64] {
            roundtrip(&TensorData::zeros(vec![2, 5], dtype));
        }
    }

    #[test]
    fn tensor_round_trip_edge_shapes() {
        // Scalar (rank 0): one element, no dims.
        roundtrip(&TensorData::zeros(vec![], DType::F32));
        // Zero-element tensor.
        roundtrip(&TensorData::zeros(vec![1, 0, 896], DType::F32));
        // A realistic prefill activation.
        roundtrip(&TensorData::zeros(vec![1, 512, 896], DType::F32));
    }

    #[test]
    fn truncated_input_rejected() {
        let t = TensorData::from_f32(vec![2, 2], &[1., 2., 3., 4.]).unwrap();
        let mut buf = Vec::new();
        encode_tensor(&t, &mut buf).unwrap();
        for cut in 0..buf.len() {
            assert!(
                decode_tensor(&buf[..cut]).is_err(),
                "truncation to {cut} bytes should not decode"
            );
        }
    }

    #[test]
    fn unknown_dtype_rejected() {
        assert!(matches!(
            decode_tensor(&[99, 0, 0, 0, 0, 0]),
            Err(WireError::UnknownDType(99))
        ));
    }

    #[test]
    fn frame_round_trip_with_and_without_tensor() {
        let t = TensorData::from_f32(vec![1, 1, 4], &[1., 2., 3., 4.]).unwrap();
        let buf = encode_frame(&("forward", 7u64), Some(&t)).unwrap();
        let (msg, got): ((String, u64), _) = decode_frame(&buf).unwrap();
        assert_eq!(msg, ("forward".to_string(), 7));
        assert_eq!(got.unwrap(), t);

        let buf = encode_frame(&("reset", 0u64), None).unwrap();
        let (msg, got): ((String, u64), _) = decode_frame(&buf).unwrap();
        assert_eq!(msg, ("reset".to_string(), 0));
        assert!(got.is_none());
    }
}
