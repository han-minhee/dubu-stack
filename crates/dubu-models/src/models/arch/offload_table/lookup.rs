use super::*;

fn deduplicate_rows(tokens: &[u32], rows: usize) -> (Vec<u32>, Vec<usize>) {
    let max_row = rows.saturating_sub(1);
    if tokens.len() == 1 {
        let r = (tokens[0] as usize).min(max_row) as u32;
        return (vec![r], vec![0]);
    }
    let mut seen: HashMap<u32, usize> = HashMap::with_capacity(tokens.len());
    let mut unique = Vec::with_capacity(tokens.len());
    let mut map = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        let r = (tok as usize).min(max_row) as u32;
        let slot = match seen.get(&r) {
            Some(&idx) => idx,
            None => {
                let idx = unique.len();
                unique.push(r);
                seen.insert(r, idx);
                idx
            }
        };
        map.push(slot);
    }
    (unique, map)
}

fn dequant_ssd_slot(format: SsdTableFormat, cols: usize, slot: &[u8]) -> Result<Vec<f32>> {
    match format {
        SsdTableFormat::Raw { dtype, .. } => cpu_dequant_slice(dtype, slot, 1, cols),
        SsdTableFormat::ShardQ8SoA { qs_row_bytes, .. } => {
            let q_row = &slot[..qs_row_bytes];
            let s_row = &slot[qs_row_bytes..];
            Ok(dequant_q8_soa_row(q_row, s_row, cols))
        }
        SsdTableFormat::ShardF8E8M0 { w_row_bytes, .. } => {
            let w_row = &slot[..w_row_bytes];
            let s_row = &slot[w_row_bytes..];
            Ok(dequant_f8_e8m0_row(w_row, s_row, cols))
        }
    }
}

fn dequant_f8_e8m0_row(w_row: &[u8], s_row: &[u8], cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(cols);
    for (block, weights) in w_row[..cols].chunks(32).enumerate() {
        let sb = s_row[block];
        let scale = if sb == 255 {
            0.0f32
        } else {
            dubu_core::core::e8m0_to_f32_half(sb) * 2.0
        };
        out.extend(weights.iter().map(|&b| {
            let v = dubu_core::core::dequantize_f8_e4m3_byte(b);
            if v.is_nan() { 0.0f32 } else { v * scale }
        }));
    }
    out
}

fn dequant_q8_soa_row(q_row: &[u8], s_row: &[u8], cols: usize) -> Vec<f32> {
    let n_blocks = cols / 32;
    let mut out = Vec::with_capacity(cols);
    for b in 0..n_blocks {
        let d = f16::from_le_bytes([s_row[b * 2], s_row[b * 2 + 1]]).to_f32();
        let qb = &q_row[b * 32..(b + 1) * 32];
        for &byte in qb {
            out.push((byte as i8) as f32 * d);
        }
    }
    out
}

pub(super) fn scatter_scaled_rows(
    mut unique_f32: Vec<f32>,
    slot_map: &[usize],
    cols: usize,
    scale: f32,
) -> Vec<f32> {
    let apply_scale = (scale - 1.0).abs() > 1e-7;
    // Deduplication keeps first-seen order. Without repeats the rows
    // already occupy their final slots, including single-token decode.
    if unique_f32.len() == slot_map.len() * cols {
        if apply_scale {
            for value in &mut unique_f32 {
                *value *= scale;
            }
        }
        return unique_f32;
    }
    let mut out = Vec::with_capacity(slot_map.len() * cols);
    for &u_idx in slot_map {
        let src = &unique_f32[u_idx * cols..(u_idx + 1) * cols];
        if apply_scale {
            out.extend(src.iter().map(|&v| v * scale));
        } else {
            out.extend_from_slice(src);
        }
    }
    out
}

pub(super) fn lookup_ssd_inner(
    inner: &SsdTableInner,
    tokens: &[u32],
    scale: f32,
) -> Result<Vec<f32>> {
    let (unique_rows, slot_map) = deduplicate_rows(tokens, inner.rows);
    let dedup_saved = tokens.len().saturating_sub(unique_rows.len());
    if dedup_saved > 0 {
        inner
            .counters
            .batch_dedup_hits
            .fetch_add(dedup_saved as u64, Ordering::Relaxed);
    }

    let n_unique = unique_rows.len();
    let slot_bytes = inner.slot_bytes;
    let mut raw_buf = vec![0u8; n_unique * slot_bytes];
    let mut misses: Vec<(usize, u32)> = Vec::new();

    for (u_idx, &row_idx) in unique_rows.iter().enumerate() {
        let dst = &mut raw_buf[u_idx * slot_bytes..(u_idx + 1) * slot_bytes];
        if inner.cache.get_into(row_idx, dst) {
            inner.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            inner.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
            misses.push((u_idx, row_idx));
        }
    }

    if !misses.is_empty() {
        let mmap_scales = inner.scales_view.as_ref().map(|sv| sv.bytes());
        let reqs: Vec<(usize, u64, usize)> = match (inner.format, mmap_scales) {
            (
                SsdTableFormat::Raw {
                    offset, row_bytes, ..
                },
                _,
            ) => misses
                .iter()
                .enumerate()
                .map(|(m_idx, &(_, row_idx))| {
                    (
                        m_idx,
                        offset + (row_idx as u64) * (row_bytes as u64),
                        row_bytes,
                    )
                })
                .collect(),
            (
                SsdTableFormat::ShardQ8SoA {
                    qs_offset,
                    qs_row_bytes,
                    scales_row_bytes,
                    ..
                },
                Some(sc_bytes),
            ) => misses
                .iter()
                .enumerate()
                .map(|(m_idx, &(u_idx, row_idx))| {
                    let ru = row_idx as usize;
                    let base = u_idx * slot_bytes;
                    raw_buf[base + qs_row_bytes..base + slot_bytes].copy_from_slice(
                        &sc_bytes[ru * scales_row_bytes..(ru + 1) * scales_row_bytes],
                    );
                    (
                        m_idx,
                        qs_offset + (row_idx as u64) * (qs_row_bytes as u64),
                        qs_row_bytes,
                    )
                })
                .collect(),
            (
                SsdTableFormat::ShardF8E8M0 {
                    w_offset,
                    w_row_bytes,
                    s_row_bytes,
                    ..
                },
                Some(sc_bytes),
            ) => misses
                .iter()
                .enumerate()
                .map(|(m_idx, &(u_idx, row_idx))| {
                    let ru = row_idx as usize;
                    let base = u_idx * slot_bytes;
                    raw_buf[base + w_row_bytes..base + slot_bytes]
                        .copy_from_slice(&sc_bytes[ru * s_row_bytes..(ru + 1) * s_row_bytes]);
                    (
                        m_idx,
                        w_offset + (row_idx as u64) * (w_row_bytes as u64),
                        w_row_bytes,
                    )
                })
                .collect(),
            (
                SsdTableFormat::ShardQ8SoA {
                    qs_offset,
                    scales_offset,
                    qs_row_bytes,
                    scales_row_bytes,
                },
                None,
            ) => {
                let mut v = Vec::with_capacity(misses.len() * 2);
                for (m_idx, &(_, row_idx)) in misses.iter().enumerate() {
                    v.push((
                        m_idx * 2,
                        qs_offset + (row_idx as u64) * (qs_row_bytes as u64),
                        qs_row_bytes,
                    ));
                    v.push((
                        m_idx * 2 + 1,
                        scales_offset + (row_idx as u64) * (scales_row_bytes as u64),
                        scales_row_bytes,
                    ));
                }
                v
            }
            (
                SsdTableFormat::ShardF8E8M0 {
                    w_offset,
                    s_offset,
                    w_row_bytes,
                    s_row_bytes,
                },
                None,
            ) => {
                let mut v = Vec::with_capacity(misses.len() * 2);
                for (m_idx, &(_, row_idx)) in misses.iter().enumerate() {
                    v.push((
                        m_idx * 2,
                        w_offset + (row_idx as u64) * (w_row_bytes as u64),
                        w_row_bytes,
                    ));
                    v.push((
                        m_idx * 2 + 1,
                        s_offset + (row_idx as u64) * (s_row_bytes as u64),
                        s_row_bytes,
                    ));
                }
                v
            }
        };

        let groups = plan_coalesced_reads(&reqs, inner.coalesce_gap, inner.max_coalesced_read);
        let total_span_bytes: u64 = groups.iter().map(|g| g.span_len as u64).sum();
        inner
            .counters
            .ssd_reads
            .fetch_add(groups.len() as u64, Ordering::Relaxed);
        inner
            .counters
            .ssd_coalesced_reads
            .fetch_add(reqs.len() as u64, Ordering::Relaxed);
        inner
            .counters
            .ssd_bytes_read
            .fetch_add(total_span_bytes, Ordering::Relaxed);

        let has_mmap_scales = mmap_scales.is_some();
        let copy_slice_to_raw = |raw_buf: &mut [u8],
                                 group: &dubu_core::core::CoalescedGroup,
                                 span: &[u8]| {
            for sl in &group.slices {
                let src = &span[sl.rel_offset..sl.rel_offset + sl.byte_len];
                match inner.format {
                    SsdTableFormat::Raw { .. } => {
                        let (u_idx, _) = misses[sl.req_idx];
                        raw_buf[u_idx * slot_bytes..(u_idx + 1) * slot_bytes].copy_from_slice(src);
                    }
                    SsdTableFormat::ShardQ8SoA {
                        qs_row_bytes: r0_len,
                        ..
                    }
                    | SsdTableFormat::ShardF8E8M0 {
                        w_row_bytes: r0_len,
                        ..
                    } if has_mmap_scales => {
                        let (u_idx, _) = misses[sl.req_idx];
                        let base = u_idx * slot_bytes;
                        raw_buf[base..base + r0_len].copy_from_slice(src);
                    }
                    SsdTableFormat::ShardQ8SoA {
                        qs_row_bytes: r0_len,
                        ..
                    }
                    | SsdTableFormat::ShardF8E8M0 {
                        w_row_bytes: r0_len,
                        ..
                    } => {
                        let m_idx = sl.req_idx / 2;
                        let is_scale = (sl.req_idx & 1) == 1;
                        let (u_idx, _) = misses[m_idx];
                        let base = u_idx * slot_bytes;
                        if is_scale {
                            raw_buf[base + r0_len..base + slot_bytes].copy_from_slice(src);
                        } else {
                            raw_buf[base..base + r0_len].copy_from_slice(src);
                        }
                    }
                }
            }
        };

        if inner.reader.parallel_uring_count() >= 2 && groups.len() >= 4 {
            struct RingPackedSpans {
                data: Vec<u8>,
                meta: Vec<(usize, usize, usize)>,
            }
            let n_rings = inner.reader.parallel_uring_count().min(8);
            let chunk_size = groups.len().div_ceil(n_rings);
            let group_spans: Vec<(u64, usize)> =
                groups.iter().map(|g| (g.file_offset, g.span_len)).collect();
            let results: Vec<Result<RingPackedSpans>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_rings);
                for (w, chunk) in group_spans.chunks(chunk_size).enumerate() {
                    let reader = &inner.reader;
                    let base_idx = w * chunk_size;
                    let est_bytes: usize = chunk.iter().map(|&(_, l)| l).sum();
                    handles.push(s.spawn(move || {
                        let mut data = Vec::with_capacity(est_bytes);
                        let mut meta = Vec::with_capacity(chunk.len());
                        reader
                            .read_batch_into_ring(w, chunk, |local_i, span| {
                                let start = data.len();
                                data.extend_from_slice(span);
                                meta.push((base_idx + local_i, start, span.len()));
                            })
                            .map_err(|e| {
                                ModelError::Core(dubu_core::core::CoreError::CacheError(
                                    e.to_string(),
                                ))
                            })?;
                        Ok(RingPackedSpans { data, meta })
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(ModelError::Core(dubu_core::core::CoreError::CacheError(
                                "io_uring worker panicked".into(),
                            )))
                        })
                    })
                    .collect()
            });
            for res in results {
                let packed = res?;
                for (g_idx, start, len) in packed.meta {
                    copy_slice_to_raw(
                        &mut raw_buf,
                        &groups[g_idx],
                        &packed.data[start..start + len],
                    );
                }
            }
        } else if inner.reader.has_batch_uring() {
            let group_spans: Vec<(u64, usize)> =
                groups.iter().map(|g| (g.file_offset, g.span_len)).collect();
            inner
                .reader
                .read_batch_into(&group_spans, |g_idx, span| {
                    copy_slice_to_raw(&mut raw_buf, &groups[g_idx], span);
                })
                .map_err(|e| {
                    ModelError::Core(dubu_core::core::CoreError::CacheError(e.to_string()))
                })?;
        } else {
            type ReadSpanJob =
                Box<dyn FnOnce() -> Result<(dubu_core::core::CoalescedGroup, Vec<u8>)> + Send>;
            let jobs: Vec<ReadSpanJob> = groups
                .into_iter()
                .map(|g| {
                    let reader = Arc::clone(&inner.reader);
                    Box::new(move || {
                        let mut span = vec![0u8; g.span_len];
                        reader
                            .read_exact_at(g.file_offset, &mut span)
                            .map_err(|e| {
                                ModelError::Core(dubu_core::core::CoreError::CacheError(
                                    e.to_string(),
                                ))
                            })?;
                        Ok((g, span))
                    }) as _
                })
                .collect();
            for res in inner.io_pool.execute_parallel(jobs) {
                let (group, span) = res?;
                copy_slice_to_raw(&mut raw_buf, &group, &span);
            }
        }

        for &(u_idx, row_idx) in &misses {
            inner.cache.insert(
                row_idx,
                &raw_buf[u_idx * slot_bytes..(u_idx + 1) * slot_bytes],
            );
        }
    }

    let cols = inner.cols;
    let format = inner.format;
    let unique_f32: Vec<f32> = if n_unique >= 32 {
        let rows_deq: Vec<Vec<f32>> = (0..n_unique)
            .into_par_iter()
            .map(|u_idx| {
                let slot = &raw_buf[u_idx * slot_bytes..(u_idx + 1) * slot_bytes];
                dequant_ssd_slot(format, cols, slot)
            })
            .collect::<Result<Vec<_>>>()?;
        rows_deq.into_iter().flatten().collect()
    } else {
        let mut flat = Vec::with_capacity(n_unique * cols);
        for u_idx in 0..n_unique {
            let slot = &raw_buf[u_idx * slot_bytes..(u_idx + 1) * slot_bytes];
            flat.extend_from_slice(&dequant_ssd_slot(format, cols, slot)?);
        }
        flat
    };

    Ok(scatter_scaled_rows(unique_f32, &slot_map, cols, scale))
}

pub(super) fn lookup_mmap_inner(
    inner: &MmapTableInner,
    tokens: &[u32],
    scale: f32,
) -> Result<Vec<f32>> {
    match &inner.source {
        MmapSource::Gguf {
            view,
            dtype,
            row_bytes,
        } => lookup_mmap_raw(
            view.bytes(),
            view.rows,
            view.cols,
            *dtype,
            *row_bytes,
            tokens,
            scale,
        ),
        MmapSource::ShardData {
            view,
            dtype,
            rows,
            cols,
            row_bytes,
        } => lookup_mmap_raw(
            view.bytes(),
            *rows,
            *cols,
            *dtype,
            *row_bytes,
            tokens,
            scale,
        ),
        MmapSource::ShardQ8SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_bytes,
            scales_row_bytes,
        } => lookup_mmap_two_plane(
            qs.bytes(),
            scales.bytes(),
            *rows,
            *cols,
            *qs_row_bytes,
            *scales_row_bytes,
            tokens,
            scale,
            dequant_q8_soa_row,
        ),
        MmapSource::ShardF8E8M0 {
            weight,
            scales,
            rows,
            cols,
            w_row_bytes,
            s_row_bytes,
        } => lookup_mmap_two_plane(
            weight.bytes(),
            scales.bytes(),
            *rows,
            *cols,
            *w_row_bytes,
            *s_row_bytes,
            tokens,
            scale,
            dequant_f8_e8m0_row,
        ),
    }
}

fn lookup_mmap_raw(
    raw: &[u8],
    rows: usize,
    cols: usize,
    dtype: DType,
    row_bytes: usize,
    tokens: &[u32],
    scale: f32,
) -> Result<Vec<f32>> {
    let (unique_rows, slot_map) = deduplicate_rows(tokens, rows);
    let unique_f32: Vec<f32> = if unique_rows.len() >= 8 {
        let rows_deq: Vec<Vec<f32>> = unique_rows
            .par_iter()
            .map(|&r| {
                let ru = r as usize;
                let slice = &raw[ru * row_bytes..(ru + 1) * row_bytes];
                cpu_dequant_slice(dtype, slice, 1, cols)
            })
            .collect::<Result<Vec<_>>>()?;
        rows_deq.into_iter().flatten().collect()
    } else {
        let mut flat = Vec::with_capacity(unique_rows.len() * cols);
        for &r in &unique_rows {
            let ru = r as usize;
            let slice = &raw[ru * row_bytes..(ru + 1) * row_bytes];
            flat.extend_from_slice(&cpu_dequant_slice(dtype, slice, 1, cols)?);
        }
        flat
    };
    Ok(scatter_scaled_rows(unique_f32, &slot_map, cols, scale))
}

#[allow(clippy::too_many_arguments)]
fn lookup_mmap_two_plane<F: Fn(&[u8], &[u8], usize) -> Vec<f32> + Sync>(
    p0_raw: &[u8],
    p1_raw: &[u8],
    rows: usize,
    cols: usize,
    p0_row_bytes: usize,
    p1_row_bytes: usize,
    tokens: &[u32],
    scale: f32,
    dequant_row: F,
) -> Result<Vec<f32>> {
    let (unique_rows, slot_map) = deduplicate_rows(tokens, rows);
    let unique_f32: Vec<f32> = if unique_rows.len() >= 8 {
        unique_rows
            .par_iter()
            .flat_map_iter(|&r| {
                let ru = r as usize;
                let r0 = &p0_raw[ru * p0_row_bytes..(ru + 1) * p0_row_bytes];
                let r1 = &p1_raw[ru * p1_row_bytes..(ru + 1) * p1_row_bytes];
                dequant_row(r0, r1, cols)
            })
            .collect()
    } else {
        let mut flat = Vec::with_capacity(unique_rows.len() * cols);
        for &r in &unique_rows {
            let ru = r as usize;
            let r0 = &p0_raw[ru * p0_row_bytes..(ru + 1) * p0_row_bytes];
            let r1 = &p1_raw[ru * p1_row_bytes..(ru + 1) * p1_row_bytes];
            flat.extend_from_slice(&dequant_row(r0, r1, cols));
        }
        flat
    };
    Ok(scatter_scaled_rows(unique_f32, &slot_map, cols, scale))
}
