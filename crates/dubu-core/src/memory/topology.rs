use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[allow(unused_imports)]
use super::budget::*;
#[allow(unused_imports)]
use super::windows_wddm_wrap::*;
#[allow(unused_imports)]
use super::*;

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

pub(super) fn infer_channel_key(
    device_locator: &str,
    bank_locator: &str,
    fallback_idx: usize,
) -> String {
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

pub(super) fn read_smbios_string(strings_slice: &[u8], one_based_idx: u8) -> String {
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

pub(super) fn parse_channel_spec_token(tok: &str, idx: usize) -> Option<(u64, u32)> {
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
