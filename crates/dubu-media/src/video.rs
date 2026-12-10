use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};

pub const VCN_CODEC_ORDER: &[&str] = &["hevc_vaapi", "av1_vaapi", "h264_vaapi", "libx265"];

#[derive(Debug, Clone, Serialize)]
pub struct TranscodeReport {
    pub codec: String,
    pub sha256: String,
    pub bytes: u64,
    pub path: String,
}

/// Build an FFmpeg argument vector targeting AMD VCN VA-API or CPU `libx265` fallback.
pub fn build_ffmpeg_args(
    input_path: &Path,
    output_tmp_path: &Path,
    codec: &str,
    render_device: &str,
    fps: u32,
    qp: u32,
) -> Result<Vec<String>> {
    ensure!(
        VCN_CODEC_ORDER.contains(&codec),
        "Unsupported video codec: {codec:?}"
    );
    let mut args = vec![
        "-y".to_owned(),
        "-hide_banner".to_owned(),
        "-loglevel".to_owned(),
        "error".to_owned(),
    ];
    if codec.ends_with("_vaapi") {
        args.extend([
            "-vaapi_device".to_owned(),
            render_device.to_owned(),
            "-i".to_owned(),
            input_path.display().to_string(),
            "-r".to_owned(),
            fps.to_string(),
            "-vf".to_owned(),
            "format=nv12,hwupload".to_owned(),
            "-c:v".to_owned(),
            codec.to_owned(),
            "-qp".to_owned(),
            qp.to_string(),
        ]);
    } else {
        args.extend([
            "-i".to_owned(),
            input_path.display().to_string(),
            "-r".to_owned(),
            fps.to_string(),
            "-pix_fmt".to_owned(),
            "yuv420p".to_owned(),
            "-c:v".to_owned(),
            codec.to_owned(),
            "-crf".to_owned(),
            qp.to_string(),
        ]);
    }
    args.extend([
        "-map".to_owned(),
        "0:v:0".to_owned(),
        "-map".to_owned(),
        "0:a?".to_owned(),
        "-c:a".to_owned(),
        "aac".to_owned(),
        "-b:a".to_owned(),
        "192k".to_owned(),
        "-movflags".to_owned(),
        "+faststart".to_owned(),
        "-f".to_owned(),
        "mp4".to_owned(),
        output_tmp_path.display().to_string(),
    ]);
    Ok(args)
}

pub fn transcode_to_mp4_atomic(
    input_path: &Path,
    scratch_dir: &Path,
    artifact_path: &Path,
    render_device: &str,
    codec_order: &[&str],
    fps: u32,
    qp: u32,
) -> Result<TranscodeReport> {
    fs::create_dir_all(scratch_dir)?;
    if let Some(parent) = artifact_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let stem = artifact_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let tmp_mp4 = scratch_dir.join(format!("{stem}.tmp.mp4"));

    let mut last_error = "no video codecs configured".to_owned();
    for &codec in codec_order {
        if tmp_mp4.exists() {
            let _ = fs::remove_file(&tmp_mp4);
        }
        let args = build_ffmpeg_args(input_path, &tmp_mp4, codec, render_device, fps, qp)?;
        let output = Command::new("ffmpeg")
            .args(&args)
            .output()
            .with_context(|| format!("invoke ffmpeg with {codec}"))?;
        if output.status.success()
            && tmp_mp4.is_file()
            && tmp_mp4.metadata().is_ok_and(|m| m.len() > 0)
        {
            let mut file = File::open(&tmp_mp4)?;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; 1024 * 1024];
            loop {
                let n = file.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
            file.sync_all()?;
            let size = file.metadata()?.len();
            drop(file);
            fs::rename(&tmp_mp4, artifact_path)?;
            return Ok(TranscodeReport {
                codec: codec.to_owned(),
                sha256: hex::encode(hasher.finalize()),
                bytes: size,
                path: artifact_path.display().to_string(),
            });
        }
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        last_error = format!("{codec} failed (status={}): {stderr}", output.status);
    }

    if tmp_mp4.exists() {
        let _ = fs::remove_file(&tmp_mp4);
    }
    bail!("Video transcoding failed across all codecs: {last_error}")
}
