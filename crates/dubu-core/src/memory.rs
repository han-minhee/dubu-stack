use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::dtype::{CoreError, Result};

/// Physical DIMM / soldered memory module descriptor parsed from SMBIOS Type 17 or OS topology.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryDimmInfo {
    pub device_locator: String,
    pub bank_locator: String,
    pub channel_key: String,
    pub capacity_bytes: u64,
    pub speed_mts: u32,
    pub data_width_bits: u16,
}

/// Aggregated physical memory controller channel capacity and transfer rate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryChannelInfo {
    pub channel_key: String,
    pub capacity_bytes: u64,
    pub speed_mts: u32,
    pub data_width_bits: u16,
    pub dimm_count: usize,
}

/// Multi-channel / asymmetrical (Intel Flex Mode) UMA memory topology.
///
/// When channels have unequal populated capacities (e.g., `8 GiB + 48 GiB` DDR5-5600),
/// only `fast_interleaved_bytes` (`min_channel * N_channels` = `16 GiB`) operates at full
/// multi-channel interleaved bandwidth (`peak_interleaved_bandwidth_gbs`), while `slow_tail_bytes`
/// (`39.51 GiB`) operates on the remaining subset of channels (`peak_tail_bandwidth_gbs`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryTopology {
    pub dimms: Vec<MemoryDimmInfo>,
    pub channels: Vec<MemoryChannelInfo>,
    pub total_reported_bytes: u64,
    pub populated_channels: usize,
    pub is_asymmetrical: bool,
    pub fast_interleaved_bytes: u64,
    pub slow_tail_bytes: u64,
    pub per_channel_bandwidth_gbs: f64,
    pub peak_interleaved_bandwidth_gbs: f64,
    pub peak_tail_bandwidth_gbs: f64,
    pub source: String,
}

fn infer_channel_key(device_locator: &str, bank_locator: &str, fallback_idx: usize) -> String {
    let combined = format!("{device_locator} {bank_locator}").to_ascii_lowercase();

    // Intel / AMI style: "Controller0-ChannelA-DIMM0" vs "Controller1-ChannelA-DIMM0"
    if let Some(ctrl_pos) = combined.find("controller") {
        let rest = &combined[ctrl_pos + "controller".len()..];
        let ctrl_digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !ctrl_digits.is_empty() {
            if let Some(ch_pos) = rest.find("channel") {
                let ch_rest = rest[ch_pos + "channel".len()..].trim_start_matches(['-', '_', ' ']);
                if let Some(ch_id) = ch_rest.chars().next()
                    && ch_id.is_ascii_alphanumeric()
                {
                    return format!("imc{ctrl_digits}-ch{}", ch_id.to_ascii_uppercase());
                }
            }
            return format!("imc{ctrl_digits}");
        }
    }

    for prefix in ["channel", "chan", "ch"] {
        if let Some(pos) = combined.find(prefix) {
            let after = combined[pos + prefix.len()..].trim_start_matches(['-', '_', ' ', ':']);
            if let Some(ch_id) = after.chars().next()
                && ch_id.is_ascii_alphanumeric()
            {
                return format!("ch{}", ch_id.to_ascii_uppercase());
            }
        }
    }

    for token in combined.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = token.strip_prefix("dimm")
            && let Some(ch) = rest.chars().next()
            && ch.is_ascii_alphabetic()
        {
            return format!("ch{}", ch.to_ascii_uppercase());
        }
        if let Some(rest) = token.strip_prefix("bank")
            && !rest.is_empty()
            && rest.chars().all(|c| c.is_ascii_digit())
        {
            return format!("bank{rest}");
        }
    }

    if !bank_locator.trim().is_empty()
        && !bank_locator.eq_ignore_ascii_case("not specified")
        && !bank_locator.eq_ignore_ascii_case("unknown")
    {
        return bank_locator.trim().to_ascii_lowercase();
    }
    if !device_locator.trim().is_empty() {
        return device_locator.trim().to_ascii_lowercase();
    }
    format!("ch{fallback_idx}")
}

fn read_smbios_string(strings_slice: &[u8], one_based_idx: u8) -> String {
    if one_based_idx == 0 {
        return String::new();
    }
    let mut cur_idx = 1u8;
    let mut start = 0usize;
    while start < strings_slice.len() {
        if strings_slice[start] == 0 {
            break;
        }
        let rel_end = strings_slice[start..]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(strings_slice.len() - start);
        if cur_idx == one_based_idx {
            return String::from_utf8_lossy(&strings_slice[start..start + rel_end])
                .trim()
                .to_owned();
        }
        cur_idx = cur_idx.saturating_add(1);
        start += rel_end + 1;
    }
    String::new()
}

/// Parse SMBIOS Type 17 (Memory Device) records from a raw SMBIOS structure table
/// (without the Windows 8-byte `RawSMBIOSData` header).
pub fn parse_smbios_type17(raw_table: &[u8]) -> Vec<MemoryDimmInfo> {
    let mut dimms = Vec::new();
    let mut i = 0usize;
    let mut dimm_idx = 0usize;

    while i + 4 <= raw_table.len() {
        let rec_type = raw_table[i];
        let rec_len = raw_table[i + 1] as usize;
        if rec_len < 4 || i + rec_len > raw_table.len() {
            break;
        }
        let mut j = i + rec_len;
        while j + 1 < raw_table.len() && !(raw_table[j] == 0 && raw_table[j + 1] == 0) {
            j += 1;
        }
        let strings_end = if j + 1 < raw_table.len() {
            j + 2
        } else {
            raw_table.len()
        };
        let strings_slice = &raw_table[i + rec_len..strings_end.min(raw_table.len())];

        if rec_type == 17 && rec_len >= 0x15 {
            let data_width_raw = u16::from_le_bytes([raw_table[i + 0x0A], raw_table[i + 0x0B]]);
            let data_width_bits = if data_width_raw == 0 || data_width_raw == 0xFFFF {
                64
            } else {
                data_width_raw
            };
            let size_raw = u16::from_le_bytes([raw_table[i + 0x0C], raw_table[i + 0x0D]]);
            let capacity_bytes = if size_raw == 0 || size_raw == 0xFFFF {
                0u64
            } else if size_raw == 0x7FFF {
                if rec_len >= 0x20 {
                    let ext_mib = u32::from_le_bytes([
                        raw_table[i + 0x1C],
                        raw_table[i + 0x1D],
                        raw_table[i + 0x1E],
                        raw_table[i + 0x1F],
                    ]) & 0x7FFF_FFFF;
                    (ext_mib as u64) * 1024 * 1024
                } else {
                    0u64
                }
            } else if (size_raw & 0x8000) != 0 {
                ((size_raw & 0x7FFF) as u64) * 1024
            } else {
                (size_raw as u64) * 1024 * 1024
            };

            if capacity_bytes > 0 {
                let dev_loc = read_smbios_string(strings_slice, raw_table[i + 0x10]);
                let bank_loc = read_smbios_string(strings_slice, raw_table[i + 0x11]);

                let speed = if rec_len >= 0x17 {
                    u16::from_le_bytes([raw_table[i + 0x15], raw_table[i + 0x16]])
                } else {
                    0
                };
                let cfg_speed = if rec_len >= 0x22 {
                    u16::from_le_bytes([raw_table[i + 0x20], raw_table[i + 0x21]])
                } else {
                    0
                };
                let ext_speed = if rec_len >= 0x58 {
                    u32::from_le_bytes([
                        raw_table[i + 0x54],
                        raw_table[i + 0x55],
                        raw_table[i + 0x56],
                        raw_table[i + 0x57],
                    ])
                } else {
                    0
                };
                let ext_cfg_speed = if rec_len >= 0x5C {
                    u32::from_le_bytes([
                        raw_table[i + 0x58],
                        raw_table[i + 0x59],
                        raw_table[i + 0x5A],
                        raw_table[i + 0x5B],
                    ])
                } else {
                    0
                };

                let speed_mts = if cfg_speed == 0xFFFF && ext_cfg_speed > 0 {
                    ext_cfg_speed
                } else if cfg_speed > 0 && cfg_speed != 0xFFFF {
                    cfg_speed as u32
                } else if speed == 0xFFFF && ext_speed > 0 {
                    ext_speed
                } else if speed > 0 && speed != 0xFFFF {
                    speed as u32
                } else {
                    0
                };

                let channel_key = infer_channel_key(&dev_loc, &bank_loc, dimm_idx);
                dimms.push(MemoryDimmInfo {
                    device_locator: dev_loc,
                    bank_locator: bank_loc,
                    channel_key,
                    capacity_bytes,
                    speed_mts,
                    data_width_bits,
                });
                dimm_idx += 1;
            }
        }

        i = strings_end;
        if rec_type == 127 {
            break;
        }
    }

    dimms
}

fn parse_channel_spec_token(tok: &str, idx: usize) -> Option<(u64, u32)> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    let t = tok.trim();
    if t.is_empty() {
        return None;
    }
    let _ = idx;
    let (cap_part, speed_part) = match t.split_once('@') {
        Some((c, s)) => (c.trim(), Some(s.trim())),
        None => (t, None),
    };
    let lower = cap_part.to_ascii_lowercase();
    let (num_str, mult) = if let Some(s) = lower.strip_suffix("gib") {
        (s, GIB)
    } else if let Some(s) = lower.strip_suffix("gb") {
        (s, GIB)
    } else if let Some(s) = lower.strip_suffix('g') {
        (s, GIB)
    } else if let Some(s) = lower.strip_suffix("mib") {
        (s, MIB)
    } else if let Some(s) = lower.strip_suffix("mb") {
        (s, MIB)
    } else if let Some(s) = lower.strip_suffix('m') {
        (s, MIB)
    } else {
        (lower.as_str(), GIB)
    };
    let val: f64 = num_str.trim().parse().ok()?;
    if !val.is_finite() || val <= 0.0 {
        return None;
    }
    let bytes = (val * mult) as u64;
    let speed = speed_part
        .and_then(|s| {
            s.trim_end_matches(|c: char| !c.is_ascii_digit())
                .parse::<u32>()
                .ok()
        })
        .unwrap_or(5600);
    Some((bytes, speed))
}

/// Parse `DUBU_MEMORY_CHANNELS` strings like `"48G@5600,8G@5600"` or `"8G+48G@5600"`.
pub fn parse_memory_channels_override(
    spec: &str,
    total_reported_bytes: u64,
) -> Option<MemoryTopology> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (body, trailing_speed) = if !trimmed.contains(',') && !trimmed.contains(';') {
        if let Some((lhs, rhs)) = trimmed.rsplit_once('@')
            && lhs.contains('+')
        {
            let spd = rhs
                .trim_end_matches(|c: char| !c.is_ascii_digit())
                .parse::<u32>()
                .ok();
            (lhs, spd)
        } else {
            (trimmed, None)
        }
    } else {
        (trimmed, None)
    };

    let mut pairs = Vec::new();
    for (idx, tok) in body.split([',', ';', '+']).enumerate() {
        if let Some((cap, spd)) = parse_channel_spec_token(tok, idx) {
            let eff_spd = if tok.contains('@') {
                spd
            } else {
                trailing_speed.unwrap_or(spd)
            };
            pairs.push((cap, eff_spd));
        }
    }
    if pairs.is_empty() {
        return None;
    }
    let sum_caps: u64 = pairs.iter().map(|(c, _)| *c).sum();
    let effective_total = if total_reported_bytes > 0 && total_reported_bytes <= sum_caps {
        total_reported_bytes
    } else {
        sum_caps
    };
    Some(MemoryTopology::from_channels_with_source(
        &pairs,
        effective_total,
        "env:DUBU_MEMORY_CHANNELS",
    ))
}

impl MemoryTopology {
    /// Construct topology from parsed SMBIOS / DMI DIMMs.
    pub fn from_dimms(
        dimms: Vec<MemoryDimmInfo>,
        total_reported_bytes: u64,
        source: impl Into<String>,
    ) -> Self {
        if dimms.is_empty() {
            return Self::symmetric_fallback(total_reported_bytes, source);
        }
        let mut by_channel: BTreeMap<String, MemoryChannelInfo> = BTreeMap::new();
        for d in &dimms {
            let entry =
                by_channel
                    .entry(d.channel_key.clone())
                    .or_insert_with(|| MemoryChannelInfo {
                        channel_key: d.channel_key.clone(),
                        capacity_bytes: 0,
                        speed_mts: d.speed_mts,
                        data_width_bits: d.data_width_bits,
                        dimm_count: 0,
                    });
            entry.capacity_bytes = entry.capacity_bytes.saturating_add(d.capacity_bytes);
            if entry.speed_mts == 0 || (d.speed_mts > 0 && d.speed_mts < entry.speed_mts) {
                entry.speed_mts = d.speed_mts;
            }
            if d.data_width_bits > 0 {
                entry.data_width_bits = d.data_width_bits;
            }
            entry.dimm_count += 1;
        }
        let channels: Vec<MemoryChannelInfo> = by_channel.into_values().collect();
        Self::finalize(dimms, channels, total_reported_bytes, source.into())
    }

    /// Construct topology directly from `(channel_bytes, speed_mts)` tuples.
    pub fn from_channels(channels: &[(u64, u32)], total_reported_bytes: u64) -> Self {
        Self::from_channels_with_source(channels, total_reported_bytes, "explicit-channels")
    }

    pub fn from_channels_with_source(
        channels: &[(u64, u32)],
        total_reported_bytes: u64,
        source: impl Into<String>,
    ) -> Self {
        let mut dimms = Vec::with_capacity(channels.len());
        let mut ch_infos = Vec::with_capacity(channels.len());
        for (idx, &(cap, speed)) in channels.iter().enumerate() {
            if cap == 0 {
                continue;
            }
            let key = format!("ch{idx}");
            dimms.push(MemoryDimmInfo {
                device_locator: format!("Channel{idx}"),
                bank_locator: key.clone(),
                channel_key: key.clone(),
                capacity_bytes: cap,
                speed_mts: speed,
                data_width_bits: 64,
            });
            ch_infos.push(MemoryChannelInfo {
                channel_key: key,
                capacity_bytes: cap,
                speed_mts: speed,
                data_width_bits: 64,
                dimm_count: 1,
            });
        }
        if ch_infos.is_empty() {
            return Self::symmetric_fallback(total_reported_bytes, source);
        }
        Self::finalize(dimms, ch_infos, total_reported_bytes, source.into())
    }

    fn symmetric_fallback(total_reported_bytes: u64, source: impl Into<String>) -> Self {
        Self {
            dimms: Vec::new(),
            channels: Vec::new(),
            total_reported_bytes,
            populated_channels: 1,
            is_asymmetrical: false,
            fast_interleaved_bytes: total_reported_bytes,
            slow_tail_bytes: 0,
            per_channel_bandwidth_gbs: 0.0,
            peak_interleaved_bandwidth_gbs: 0.0,
            peak_tail_bandwidth_gbs: 0.0,
            source: source.into(),
        }
    }

    fn finalize(
        dimms: Vec<MemoryDimmInfo>,
        channels: Vec<MemoryChannelInfo>,
        total_reported_bytes: u64,
        source: String,
    ) -> Self {
        let populated_channels = channels.len().max(1);
        let min_channel = channels
            .iter()
            .map(|c| c.capacity_bytes)
            .min()
            .unwrap_or(total_reported_bytes);
        let max_channel = channels
            .iter()
            .map(|c| c.capacity_bytes)
            .max()
            .unwrap_or(total_reported_bytes);

        let is_asymmetrical = populated_channels >= 2
            && max_channel > 0
            && (max_channel.saturating_sub(min_channel)).saturating_mul(20) > max_channel;

        let effective_total = if total_reported_bytes > 0 {
            total_reported_bytes
        } else {
            channels.iter().map(|c| c.capacity_bytes).sum()
        };

        let fast_interleaved_bytes = if is_asymmetrical {
            min_channel
                .saturating_mul(populated_channels as u64)
                .min(effective_total)
        } else {
            effective_total
        };
        let slow_tail_bytes = effective_total.saturating_sub(fast_interleaved_bytes);

        let min_speed = channels
            .iter()
            .filter(|c| c.speed_mts > 0)
            .map(|c| c.speed_mts)
            .min()
            .unwrap_or(0);
        let typical_width_bits = channels
            .iter()
            .filter(|c| c.data_width_bits > 0)
            .map(|c| c.data_width_bits)
            .min()
            .unwrap_or(64);
        let bytes_per_transfer = (typical_width_bits / 8).clamp(4, 16) as f64;
        let per_channel_bandwidth_gbs = if min_speed > 0 {
            (min_speed as f64) * bytes_per_transfer / 1000.0
        } else {
            0.0
        };
        let peak_interleaved_bandwidth_gbs =
            per_channel_bandwidth_gbs * (populated_channels as f64);

        let peak_tail_bandwidth_gbs = if is_asymmetrical && per_channel_bandwidth_gbs > 0.0 {
            let tail_channels = channels
                .iter()
                .filter(|c| c.capacity_bytes.saturating_sub(min_channel) * 20 > c.capacity_bytes)
                .count()
                .max(1);
            per_channel_bandwidth_gbs * (tail_channels as f64)
        } else {
            peak_interleaved_bandwidth_gbs
        };

        Self {
            dimms,
            channels,
            total_reported_bytes: effective_total,
            populated_channels,
            is_asymmetrical,
            fast_interleaved_bytes,
            slow_tail_bytes,
            per_channel_bandwidth_gbs,
            peak_interleaved_bandwidth_gbs,
            peak_tail_bandwidth_gbs,
            source,
        }
    }

    /// Detect host memory DIMM/channel topology via `DUBU_MEMORY_CHANNELS` or OS SMBIOS/DMI tables.
    pub fn detect() -> Self {
        let total_ram = UmaMemoryBudget::detect_system_ram();
        if let Ok(env_spec) = std::env::var("DUBU_MEMORY_CHANNELS")
            && let Some(topo) = parse_memory_channels_override(&env_spec, total_ram)
        {
            return topo;
        }

        #[cfg(target_os = "windows")]
        {
            const RSMB_SIG: u32 = 0x5253_4D42; // 'RSMB'
            unsafe extern "system" {
                fn GetSystemFirmwareTable(
                    firmware_table_provider_signature: u32,
                    firmware_table_id: u32,
                    p_firmware_table_buffer: *mut u8,
                    buffer_size: u32,
                ) -> u32;
            }
            // SAFETY: Query required buffer length with null pointer and zero size.
            let needed = unsafe { GetSystemFirmwareTable(RSMB_SIG, 0, core::ptr::null_mut(), 0) };
            if needed > 8 && needed < 16 * 1024 * 1024 {
                let mut buf = vec![0u8; needed as usize];
                // SAFETY: `buf` has exact length `needed`.
                let written =
                    unsafe { GetSystemFirmwareTable(RSMB_SIG, 0, buf.as_mut_ptr(), needed) };
                if written > 8 && (written as usize) <= buf.len() {
                    let dimms = parse_smbios_type17(&buf[8..written as usize]);
                    if !dimms.is_empty() {
                        return Self::from_dimms(dimms, total_ram, "windows-smbios-rsmb");
                    }
                }
            }
        }

        #[cfg(target_os = "linux")]
        {
            if let Ok(dmi) = std::fs::read("/sys/firmware/dmi/tables/DMI") {
                let dimms = parse_smbios_type17(&dmi);
                if !dimms.is_empty() {
                    return Self::from_dimms(dimms, total_ram, "linux-sysfs-dmi");
                }
            }
            if let Ok(entries) = std::fs::read_dir("/sys/devices/system/edac/mc") {
                let mut dimms = Vec::new();
                for entry in entries.filter_map(|e| e.ok()) {
                    let mc_name = entry.file_name().to_string_lossy().to_string();
                    if let Ok(sub) = std::fs::read_dir(entry.path()) {
                        for d_entry in sub.filter_map(|e| e.ok()) {
                            let d_name = d_entry.file_name().to_string_lossy().to_string();
                            if !d_name.starts_with("dimm") && !d_name.starts_with("rank") {
                                continue;
                            }
                            let size_mb = std::fs::read_to_string(d_entry.path().join("size"))
                                .ok()
                                .and_then(|s| s.trim().parse::<u64>().ok())
                                .unwrap_or(0);
                            if size_mb > 0 {
                                let label =
                                    std::fs::read_to_string(d_entry.path().join("dimm_label"))
                                        .unwrap_or_else(|_| d_name.clone());
                                let ch_key = infer_channel_key(&label, &mc_name, dimms.len());
                                dimms.push(MemoryDimmInfo {
                                    device_locator: label.trim().to_owned(),
                                    bank_locator: mc_name.clone(),
                                    channel_key: ch_key,
                                    capacity_bytes: size_mb * 1024 * 1024,
                                    speed_mts: 0,
                                    data_width_bits: 64,
                                });
                            }
                        }
                    }
                }
                if !dimms.is_empty() {
                    return Self::from_dimms(dimms, total_ram, "linux-edac");
                }
            }
        }

        Self::symmetric_fallback(total_ram, "os-total-fallback")
    }

    /// Allocatable capacity inside the full-bandwidth interleaved zone after reserving OS headroom.
    pub fn fast_zone_allocatable_bytes(&self, reserve_bytes: u64) -> u64 {
        self.fast_interleaved_bytes
            .saturating_sub(reserve_bytes.min(self.fast_interleaved_bytes / 2))
    }

    /// Harmonic-weighted effective UMA bandwidth (GB/s) for a working set of `working_set_bytes`
    /// when `os_resident_bytes` already occupy part of the fast interleaved zone.
    pub fn effective_bandwidth_gbs(&self, working_set_bytes: u64, os_resident_bytes: u64) -> f64 {
        if self.peak_interleaved_bandwidth_gbs <= 0.0 || working_set_bytes == 0 {
            return self.peak_interleaved_bandwidth_gbs;
        }
        if !self.is_asymmetrical || self.peak_tail_bandwidth_gbs <= 0.0 {
            return self.peak_interleaved_bandwidth_gbs;
        }
        let fast_avail = self
            .fast_interleaved_bytes
            .saturating_sub(os_resident_bytes);
        let fast_bytes = working_set_bytes.min(fast_avail) as f64;
        let slow_bytes = working_set_bytes.saturating_sub(fast_avail) as f64;
        if slow_bytes <= 0.0 {
            return self.peak_interleaved_bandwidth_gbs;
        }
        let total = fast_bytes + slow_bytes;
        let time = fast_bytes / self.peak_interleaved_bandwidth_gbs
            + slow_bytes / self.peak_tail_bandwidth_gbs;
        if time > 0.0 {
            total / time
        } else {
            self.peak_interleaved_bandwidth_gbs
        }
    }
}

/// Tracks shared UMA physical RAM budget and enforces admission before allocating
/// model weights, paged KV blocks, and execution scratch buffers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UmaMemoryBudget {
    /// Total physical system / UMA memory in bytes.
    pub total_system_bytes: u64,
    /// Safety reserve kept free for OS / compositor / runtime.
    pub reserve_bytes: u64,
    /// Bytes backed by full multi-channel interleaved RAM (equals `total_system_bytes` on symmetric hosts).
    #[serde(default)]
    pub fast_interleaved_bytes: u64,
    /// True when populated memory channels are asymmetrical (e.g. Flex Mode 8 GiB + 48 GiB).
    #[serde(default)]
    pub is_asymmetrical: bool,
    pub weights_bytes: u64,
    /// Host-resident UMA weight tables (e.g. Gemma 4 / Qwen 4 per-layer embeddings or bounded DRAM cache).
    #[serde(default)]
    pub host_weights_bytes: u64,
    /// Weights kept offloaded on SSD (excluded from physical RAM admission budget).
    #[serde(default)]
    pub ssd_offload_bytes: u64,
    /// Model weights assigned to NPU execution (counts against physical UMA RAM).
    #[serde(default)]
    pub npu_weights_bytes: u64,
    /// Scratch and KV buffers reserved for NPU execution (counts against physical UMA RAM).
    #[serde(default)]
    pub npu_scratch_bytes: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
}

impl UmaMemoryBudget {
    /// Construct a budget reserving `reserve_fraction` (typically 0.10 = 10%, matching `dubu-llm`).
    pub fn new(total_system_bytes: u64, reserve_fraction: f64) -> Self {
        let safe_fraction = if reserve_fraction.is_finite() {
            reserve_fraction
        } else {
            0.15
        };
        let clamped = safe_fraction.clamp(0.05, 0.50);
        let reserve_bytes = ((total_system_bytes as f64) * clamped) as u64;
        Self {
            total_system_bytes,
            reserve_bytes,
            fast_interleaved_bytes: total_system_bytes,
            is_asymmetrical: false,
            weights_bytes: 0,
            host_weights_bytes: 0,
            ssd_offload_bytes: 0,
            npu_weights_bytes: 0,
            npu_scratch_bytes: 0,
            kv_cache_bytes: 0,
            scratch_bytes: 0,
        }
    }

    /// Construct a single-device UMA budget tuned for the host's physical memory tier.
    ///
    /// Covers compact 16–24 GiB systems up through 64 GiB / 128 GiB / 192 GiB / 512 GiB
    /// workstations (e.g. Gorgon Halo, Strix Halo, Apple M3/M5 Ultra) without over-reserving RAM.
    pub fn for_system_uma(total_system_bytes: u64) -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        let is_macos = cfg!(target_os = "macos");
        let reserve_bytes = if total_system_bytes <= 24 * GIB {
            let frac = ((total_system_bytes as f64) * 0.15) as u64;
            let floor = (7 * GIB) / 2; // 3.5 GiB
            frac.max(floor).min(total_system_bytes / 2)
        } else if total_system_bytes < 64 * GIB {
            if is_macos {
                let frac = ((total_system_bytes as f64) * 0.15) as u64;
                frac.clamp(4 * GIB, 6 * GIB)
            } else {
                (((total_system_bytes as f64) * 0.10) as u64).max(4 * GIB)
            }
        } else if total_system_bytes < 96 * GIB {
            // 64 GiB tier (e.g. 64 GiB Gorgon Halo, M4/M5 Pro): reserve up to 8 GiB.
            if is_macos {
                8 * GIB
            } else {
                (((total_system_bytes as f64) * 0.10) as u64).min(8 * GIB)
            }
        } else if total_system_bytes < 160 * GIB {
            // 96–128 GiB tier (Strix/Gorgon Halo 128 GiB, M4/M5 Max, NVIDIA GB10).
            if is_macos {
                12 * GIB
            } else {
                (((total_system_bytes as f64) * 0.10) as u64).min(10 * GIB)
            }
        } else {
            // >= 160 GiB tier (192 GiB Gorgon Halo, 192–512 GiB M3/M5 Ultra).
            if is_macos { 16 * GIB } else { 12 * GIB }
        };
        Self {
            total_system_bytes,
            reserve_bytes,
            fast_interleaved_bytes: total_system_bytes,
            is_asymmetrical: false,
            weights_bytes: 0,
            host_weights_bytes: 0,
            ssd_offload_bytes: 0,
            npu_weights_bytes: 0,
            npu_scratch_bytes: 0,
            kv_cache_bytes: 0,
            scratch_bytes: 0,
        }
    }

    /// Construct a UMA budget calibrated to detected multi-channel / Flex Mode topology.
    pub fn for_topology(topo: &MemoryTopology) -> Self {
        let mut budget = Self::for_system_uma(topo.total_reported_bytes);
        budget.fast_interleaved_bytes = topo.fast_interleaved_bytes;
        budget.is_asymmetrical = topo.is_asymmetrical;
        budget
    }

    /// Remaining allocatable headroom inside the full-bandwidth interleaved zone.
    pub fn fast_zone_headroom_bytes(&self) -> u64 {
        let fast = if self.fast_interleaved_bytes > 0 {
            self.fast_interleaved_bytes
        } else {
            self.total_system_bytes
        };
        let fast_usable = fast.saturating_sub(self.reserve_bytes.min(fast / 2));
        fast_usable.saturating_sub(self.allocated_bytes())
    }

    /// Query host physical RAM using OS APIs when available, falling back to 16 GiB.
    pub fn detect_system_ram() -> u64 {
        #[cfg(target_os = "macos")]
        {
            unsafe extern "C" {
                fn sysctlbyname(
                    name: *const core::ffi::c_char,
                    oldp: *mut core::ffi::c_void,
                    oldlenp: *mut usize,
                    newp: *const core::ffi::c_void,
                    newlen: usize,
                ) -> core::ffi::c_int;
            }
            let mut memsize: u64 = 0;
            let mut size = std::mem::size_of::<u64>();
            // SAFETY: `c"hw.memsize"` is NUL-terminated and `memsize` is a writable `u64`.
            if unsafe {
                sysctlbyname(
                    c"hw.memsize".as_ptr(),
                    (&raw mut memsize).cast(),
                    &raw mut size,
                    core::ptr::null(),
                    0,
                )
            } == 0
                && size == std::mem::size_of::<u64>()
                && memsize > 0
            {
                return memsize;
            }
        }
        #[cfg(target_os = "windows")]
        {
            #[repr(C)]
            #[allow(non_snake_case)]
            struct MemoryStatusEx {
                dwLength: u32,
                dwMemoryLoad: u32,
                ullTotalPhys: u64,
                ullAvailPhys: u64,
                ullTotalPageFile: u64,
                ullAvailPageFile: u64,
                ullTotalVirtual: u64,
                ullAvailVirtual: u64,
                ullAvailExtendedVirtual: u64,
            }
            unsafe extern "system" {
                fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
            }
            let mut status = MemoryStatusEx {
                dwLength: std::mem::size_of::<MemoryStatusEx>() as u32,
                dwMemoryLoad: 0,
                ullTotalPhys: 0,
                ullAvailPhys: 0,
                ullTotalPageFile: 0,
                ullAvailPageFile: 0,
                ullTotalVirtual: 0,
                ullAvailVirtual: 0,
                ullAvailExtendedVirtual: 0,
            };
            // SAFETY: `status` is properly initialized with exact `dwLength`.
            if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ullTotalPhys > 0 {
                return status.ullTotalPhys;
            }
        }
        #[cfg(target_os = "linux")]
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:")
                    && let Some(kb_str) = rest.split_whitespace().next()
                    && let Ok(kb) = kb_str.parse::<u64>()
                {
                    return kb * 1024;
                }
            }
        }
        // Portable fallback when procfs is absent; callers can override via CLI/config.
        16 * 1024 * 1024 * 1024
    }

    pub fn allocatable_bytes(&self) -> u64 {
        self.total_system_bytes.saturating_sub(self.reserve_bytes)
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.host_weights_bytes)
            .saturating_add(self.npu_weights_bytes)
            .saturating_add(self.npu_scratch_bytes)
            .saturating_add(self.kv_cache_bytes)
            .saturating_add(self.scratch_bytes)
    }

    pub fn remaining_bytes(&self) -> u64 {
        self.allocatable_bytes()
            .saturating_sub(self.allocated_bytes())
    }

    pub fn admit(&mut self, weights: u64, kv_cache: u64, scratch: u64) -> Result<()> {
        self.admit_with_host(weights, 0, kv_cache, scratch)
    }

    pub fn admit_with_host(
        &mut self,
        gpu_weights: u64,
        host_weights: u64,
        kv_cache: u64,
        scratch: u64,
    ) -> Result<()> {
        self.admit_with_offload(gpu_weights, host_weights, 0, kv_cache, scratch)
    }

    pub fn admit_with_offload(
        &mut self,
        gpu_weights: u64,
        host_weights: u64,
        ssd_offload: u64,
        kv_cache: u64,
        scratch: u64,
    ) -> Result<()> {
        self.admit_with_npu(
            gpu_weights,
            host_weights,
            ssd_offload,
            0,
            0,
            kv_cache,
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn admit_with_npu(
        &mut self,
        gpu_weights: u64,
        host_weights: u64,
        ssd_offload: u64,
        npu_weights: u64,
        npu_scratch: u64,
        kv_cache: u64,
        scratch: u64,
    ) -> Result<()> {
        let needed = gpu_weights
            .checked_add(host_weights)
            .and_then(|v| v.checked_add(npu_weights))
            .and_then(|v| v.checked_add(npu_scratch))
            .and_then(|v| v.checked_add(kv_cache))
            .and_then(|v| v.checked_add(scratch))
            .ok_or_else(|| {
                CoreError::OutOfUmaMemory("requested UMA memory total overflows u64".into())
            })?;
        if needed > self.allocatable_bytes() {
            return Err(CoreError::OutOfUmaMemory(format!(
                "requested {:.2} GiB (gpu_weights={:.2} GiB, host_weights={:.2} GiB, npu_weights={:.2} GiB, npu_scratch={:.2} GiB, kv={:.2} GiB, scratch={:.2} GiB; ssd_offload={:.2} GiB) exceeds UMA allocatable {:.2} GiB (total {:.2} GiB, reserve {:.2} GiB)",
                needed as f64 / (1024.0 * 1024.0 * 1024.0),
                gpu_weights as f64 / (1024.0 * 1024.0 * 1024.0),
                host_weights as f64 / (1024.0 * 1024.0 * 1024.0),
                npu_weights as f64 / (1024.0 * 1024.0 * 1024.0),
                npu_scratch as f64 / (1024.0 * 1024.0 * 1024.0),
                kv_cache as f64 / (1024.0 * 1024.0 * 1024.0),
                scratch as f64 / (1024.0 * 1024.0 * 1024.0),
                ssd_offload as f64 / (1024.0 * 1024.0 * 1024.0),
                self.allocatable_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                self.total_system_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                self.reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            )));
        }
        self.weights_bytes = gpu_weights;
        self.host_weights_bytes = host_weights;
        self.ssd_offload_bytes = ssd_offload;
        self.npu_weights_bytes = npu_weights;
        self.npu_scratch_bytes = npu_scratch;
        self.kv_cache_bytes = kv_cache;
        self.scratch_bytes = scratch;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn uma_budget_24gb_reserves_os_headroom_and_counts_host_weights() {
        let mut budget = UmaMemoryBudget::for_system_uma(24 * GIB);
        // 15% of 24 GiB = 3.6 GiB (>= 3.5 GiB floor) -> ~20.4 GiB allocatable
        assert!(budget.reserve_bytes >= (7 * GIB) / 2);
        let allocatable = budget.allocatable_bytes();
        assert!(allocatable > 20 * GIB && allocatable < 21 * GIB);

        // GPU weights (10 GiB) + host weights (8 GiB) + KV (1 GiB) + scratch (1 GiB) = 20 GiB -> fits
        budget
            .admit_with_host(10 * GIB, 8 * GIB, GIB, GIB)
            .expect("20 GiB total fits within ~20.4 GiB allocatable");
        assert_eq!(budget.allocated_bytes(), 20 * GIB);

        // Exceeding allocatable via combined GPU + host weights is rejected
        let err = budget
            .admit_with_host(12 * GIB, 8 * GIB, GIB, 0)
            .expect_err("21 GiB total must exceed ~20.4 GiB allocatable");
        assert!(matches!(err, CoreError::OutOfUmaMemory(_)));
    }

    #[test]
    fn uma_budget_tier_reserve_scales_for_large_uma() {
        let budget_64 = UmaMemoryBudget::for_system_uma(64 * GIB);
        let budget_128 = UmaMemoryBudget::for_system_uma(128 * GIB);
        let budget_192 = UmaMemoryBudget::for_system_uma(192 * GIB);
        let budget_512 = UmaMemoryBudget::for_system_uma(512 * GIB);
        if cfg!(target_os = "macos") {
            assert_eq!(budget_64.reserve_bytes, 8 * GIB);
            assert_eq!(budget_128.reserve_bytes, 12 * GIB);
            assert_eq!(budget_192.reserve_bytes, 16 * GIB);
            assert_eq!(budget_512.reserve_bytes, 16 * GIB);
        } else {
            assert!(budget_64.reserve_bytes <= 8 * GIB);
            assert_eq!(budget_128.reserve_bytes, 10 * GIB);
            assert_eq!(budget_192.reserve_bytes, 12 * GIB);
            assert_eq!(budget_512.reserve_bytes, 12 * GIB);
        }
    }

    #[test]
    fn uma_budget_excludes_ssd_offload_from_ram_admission() {
        let mut budget = UmaMemoryBudget::for_system_uma(24 * GIB);
        // 36 GiB SSD-offloaded Engram table + 256 MiB DRAM hot cache fits easily in 24 GiB UMA.
        budget
            .admit_with_offload(
                14 * GIB,
                256 * 1024 * 1024,
                36 * GIB,
                2 * GIB,
                512 * 1024 * 1024,
            )
            .expect("36 GiB SSD offload must not count against UMA RAM");
        assert_eq!(budget.ssd_offload_bytes, 36 * GIB);
        assert!(budget.allocated_bytes() < 17 * GIB);
    }

    #[test]
    fn uma_budget_admit_with_npu_tracks_and_rejects_oom() {
        let mut budget = UmaMemoryBudget::for_system_uma(24 * GIB);
        budget
            .admit_with_npu(
                14 * GIB,
                0,
                0,
                2 * GIB,
                512 * 1024 * 1024,
                2 * GIB,
                512 * 1024 * 1024,
            )
            .expect("19 GiB combined GPU + NPU must fit in 24 GiB UMA");
        assert_eq!(budget.npu_weights_bytes, 2 * GIB);
        assert_eq!(budget.npu_scratch_bytes, 512 * 1024 * 1024);
        assert_eq!(budget.allocated_bytes(), 19 * GIB);

        let err = budget
            .admit_with_npu(
                14 * GIB,
                0,
                0,
                6 * GIB,
                512 * 1024 * 1024,
                2 * GIB,
                512 * 1024 * 1024,
            )
            .expect_err("23 GiB combined GPU + NPU must fail UMA admission");
        assert!(matches!(err, CoreError::OutOfUmaMemory(_)));
    }

    #[test]
    fn smbios_type17_parses_asymmetrical_48g_plus_8g_flex_mode() {
        let mut raw = Vec::new();
        // Record 1: 48 GiB (size=0x7FFF, ext_size=49152 MiB), speed=5600, cfg_speed=5600
        let mut rec1 = vec![0u8; 100];
        rec1[0] = 17; // Type 17
        rec1[1] = 100; // length
        rec1[0x0A..0x0C].copy_from_slice(&64u16.to_le_bytes());
        rec1[0x0C..0x0E].copy_from_slice(&0x7FFFu16.to_le_bytes());
        rec1[0x10] = 1; // device locator string #1
        rec1[0x11] = 2; // bank locator string #2
        rec1[0x15..0x17].copy_from_slice(&5600u16.to_le_bytes());
        rec1[0x1C..0x20].copy_from_slice(&49152u32.to_le_bytes());
        rec1[0x20..0x22].copy_from_slice(&5600u16.to_le_bytes());
        raw.extend_from_slice(&rec1);
        raw.extend_from_slice(b"Controller0-ChannelA-DIMM0\0BANK 0\0\0");

        // Record 2: 8 GiB (size=0x2000 MiB), speed=5600, cfg_speed=5600
        let mut rec2 = vec![0u8; 100];
        rec2[0] = 17;
        rec2[1] = 100;
        rec2[0x0A..0x0C].copy_from_slice(&64u16.to_le_bytes());
        rec2[0x0C..0x0E].copy_from_slice(&0x2000u16.to_le_bytes());
        rec2[0x10] = 1;
        rec2[0x11] = 2;
        rec2[0x15..0x17].copy_from_slice(&5600u16.to_le_bytes());
        rec2[0x20..0x22].copy_from_slice(&5600u16.to_le_bytes());
        raw.extend_from_slice(&rec2);
        raw.extend_from_slice(b"Controller1-ChannelA-DIMM0\0BANK 1\0\0");

        let dimms = parse_smbios_type17(&raw);
        assert_eq!(dimms.len(), 2);
        assert_eq!(dimms[0].capacity_bytes, 48 * GIB);
        assert_eq!(dimms[1].capacity_bytes, 8 * GIB);
        assert_ne!(dimms[0].channel_key, dimms[1].channel_key);

        let total_os = (55.51 * (GIB as f64)) as u64;
        let topo = MemoryTopology::from_dimms(dimms, total_os, "test-smbios");
        assert_eq!(topo.populated_channels, 2);
        assert!(topo.is_asymmetrical);
        assert_eq!(topo.fast_interleaved_bytes, 16 * GIB);
        assert_eq!(topo.slow_tail_bytes, total_os - 16 * GIB);
        assert!((topo.per_channel_bandwidth_gbs - 44.8).abs() < 1e-6);
        assert!((topo.peak_interleaved_bandwidth_gbs - 89.6).abs() < 1e-6);
        assert!((topo.peak_tail_bandwidth_gbs - 44.8).abs() < 1e-6);

        let bw_inside = topo.effective_bandwidth_gbs(12 * GIB, 2 * GIB);
        let bw_spill = topo.effective_bandwidth_gbs(36 * GIB, 2 * GIB);
        assert!((bw_inside - 89.6).abs() < 1e-6);
        assert!(bw_spill < bw_inside && bw_spill > 44.8);

        let budget = UmaMemoryBudget::for_topology(&topo);
        assert!(budget.is_asymmetrical);
        assert_eq!(budget.fast_interleaved_bytes, 16 * GIB);
    }

    #[test]
    fn memory_topology_symmetric_dual_and_quad_and_env_override() {
        let sym2 = MemoryTopology::from_channels(&[(32 * GIB, 8000), (32 * GIB, 8000)], 64 * GIB);
        assert!(!sym2.is_asymmetrical);
        assert_eq!(sym2.fast_interleaved_bytes, 64 * GIB);
        assert_eq!(sym2.slow_tail_bytes, 0);
        assert!((sym2.peak_interleaved_bandwidth_gbs - 128.0).abs() < 1e-6);

        let sym4 = MemoryTopology::from_channels(
            &[
                (32 * GIB, 8000),
                (32 * GIB, 8000),
                (32 * GIB, 8000),
                (32 * GIB, 8000),
            ],
            128 * GIB,
        );
        assert!(!sym4.is_asymmetrical);
        assert_eq!(sym4.populated_channels, 4);
        assert!((sym4.peak_interleaved_bandwidth_gbs - 256.0).abs() < 1e-6);

        let parsed = parse_memory_channels_override("8G+48G@5600", 56 * GIB).unwrap();
        assert!(parsed.is_asymmetrical);
        assert_eq!(parsed.fast_interleaved_bytes, 16 * GIB);
        assert!((parsed.peak_interleaved_bandwidth_gbs - 89.6).abs() < 1e-6);
    }
}
