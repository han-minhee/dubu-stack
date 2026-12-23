use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DimmRecord {
    pub device_locator: String,
    pub bank_locator: String,
    pub channel_key: String,
    pub capacity_bytes: u64,
    pub speed_mts: u32,
    pub data_width_bits: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelSummary {
    pub channel_key: String,
    pub capacity_bytes: u64,
    pub speed_mts: u32,
    pub data_width_bits: u16,
    pub dimm_count: usize,
}

/// Asymmetrical (Flex Mode) vs symmetric channel capacity breakdown parsed from SMBIOS Type 17.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlexModeTopology {
    pub dimms: Vec<DimmRecord>,
    pub channels: Vec<ChannelSummary>,
    pub total_bytes: u64,
    pub is_asymmetrical: bool,
    pub fast_interleaved_bytes: u64,
    pub slow_tail_bytes: u64,
    pub peak_interleaved_bw_bytes_per_sec: f64,
    pub peak_tail_bw_bytes_per_sec: f64,
}

fn infer_channel_key(device_locator: &str, bank_locator: &str, fallback_idx: usize) -> String {
    let combined = format!("{device_locator} {bank_locator}").to_ascii_lowercase();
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
    let mut cur = 1u8;
    let mut start = 0usize;
    while start < strings_slice.len() && strings_slice[start] != 0 {
        let rel_end = strings_slice[start..]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(strings_slice.len() - start);
        if cur == one_based_idx {
            return String::from_utf8_lossy(&strings_slice[start..start + rel_end])
                .trim()
                .to_owned();
        }
        cur = cur.saturating_add(1);
        start += rel_end + 1;
    }
    String::new()
}

/// Parse SMBIOS Type 17 records (without the 8-byte Windows `RawSMBIOSData` header).
pub fn parse_smbios_type17(raw_table: &[u8]) -> Vec<DimmRecord> {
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
            let width_raw = u16::from_le_bytes([raw_table[i + 0x0A], raw_table[i + 0x0B]]);
            let data_width_bits = if width_raw == 0 || width_raw == 0xFFFF {
                64
            } else {
                width_raw
            };
            let size_raw = u16::from_le_bytes([raw_table[i + 0x0C], raw_table[i + 0x0D]]);
            let capacity_bytes = if size_raw == 0 || size_raw == 0xFFFF {
                0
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
                    0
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
                dimms.push(DimmRecord {
                    channel_key: infer_channel_key(&dev_loc, &bank_loc, dimm_idx),
                    device_locator: dev_loc,
                    bank_locator: bank_loc,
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

impl FlexModeTopology {
    pub fn from_dimms(dimms: Vec<DimmRecord>, total_reported_bytes: u64) -> Self {
        if dimms.is_empty() {
            return Self {
                dimms,
                channels: Vec::new(),
                total_bytes: total_reported_bytes,
                is_asymmetrical: false,
                fast_interleaved_bytes: total_reported_bytes,
                slow_tail_bytes: 0,
                peak_interleaved_bw_bytes_per_sec: 0.0,
                peak_tail_bw_bytes_per_sec: 0.0,
            };
        }
        let mut by_ch: BTreeMap<String, ChannelSummary> = BTreeMap::new();
        for d in &dimms {
            let entry = by_ch
                .entry(d.channel_key.clone())
                .or_insert_with(|| ChannelSummary {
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
        let channels: Vec<ChannelSummary> = by_ch.into_values().collect();
        let populated = channels.len().max(1);
        let min_ch = channels
            .iter()
            .map(|c| c.capacity_bytes)
            .min()
            .unwrap_or(total_reported_bytes);
        let max_ch = channels
            .iter()
            .map(|c| c.capacity_bytes)
            .max()
            .unwrap_or(total_reported_bytes);
        let is_asymmetrical = populated >= 2
            && max_ch > 0
            && (max_ch.saturating_sub(min_ch)).saturating_mul(20) > max_ch;
        let total = if total_reported_bytes > 0 {
            total_reported_bytes
        } else {
            channels.iter().map(|c| c.capacity_bytes).sum()
        };
        let fast_interleaved_bytes = if is_asymmetrical {
            min_ch.saturating_mul(populated as u64).min(total)
        } else {
            total
        };
        let slow_tail_bytes = total.saturating_sub(fast_interleaved_bytes);
        let min_speed = channels
            .iter()
            .filter(|c| c.speed_mts > 0)
            .map(|c| c.speed_mts)
            .min()
            .unwrap_or(0);
        let width_bits = channels
            .iter()
            .filter(|c| c.data_width_bits > 0)
            .map(|c| c.data_width_bits)
            .min()
            .unwrap_or(64);
        let per_ch_bw = (min_speed as f64) * ((width_bits / 8).clamp(4, 16) as f64) * 1.0e6;
        let peak_interleaved_bw_bytes_per_sec = per_ch_bw * (populated as f64);
        let peak_tail_bw_bytes_per_sec = if is_asymmetrical && per_ch_bw > 0.0 {
            let tail_ch = channels
                .iter()
                .filter(|c| {
                    c.capacity_bytes.saturating_sub(min_ch).saturating_mul(20) > c.capacity_bytes
                })
                .count()
                .max(1);
            per_ch_bw * (tail_ch as f64)
        } else {
            peak_interleaved_bw_bytes_per_sec
        };
        Self {
            dimms,
            channels,
            total_bytes: total,
            is_asymmetrical,
            fast_interleaved_bytes,
            slow_tail_bytes,
            peak_interleaved_bw_bytes_per_sec,
            peak_tail_bw_bytes_per_sec,
        }
    }
}
