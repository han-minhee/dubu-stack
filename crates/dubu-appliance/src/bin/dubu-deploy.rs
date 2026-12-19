#[cfg(target_os = "linux")]
mod host {
    use std::env;
    use std::ffi::{OsStr, OsString};
    use std::fs::{self, OpenOptions};
    use std::io::{self, Write};
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};

    use anyhow::{Context, Result, bail, ensure};
    use dubu_appliance::linux::{
        Transport, device_group, gpu_sysfs, gtt_bytes, memory_bytes, property, render_path,
        setting, topology, uid,
    };

    fn compose_options(args: &[OsString]) -> Result<Vec<&OsStr>> {
        let mut project = Vec::new();
        let mut iter = args.iter().map(OsString::as_os_str);
        while let Some(arg) = iter.next() {
            let value = arg.to_str().context("expected a UTF-8 Compose option")?;
            let flag = value.split_once('=').map_or(value, |(flag, _)| flag);
            let with_value = [
                "--ansi",
                "--env-file",
                "-f",
                "--file",
                "--parallel",
                "--profile",
                "--progress",
                "--project-directory",
                "-p",
                "--project-name",
            ];
            if with_value.contains(&value) {
                let next = iter
                    .next()
                    .with_context(|| format!("missing value for {value}"))?;
                ensure!(
                    !(matches!(value, "-f" | "--file") && next == "-"),
                    "export transport settings when reading Compose from stdin"
                );
                project.extend([arg, next]);
            } else if matches!(value, "-f-" | "-f=-" | "--file=-") {
                bail!("export transport settings when reading Compose from stdin");
            } else if with_value.contains(&flag)
                || (value.starts_with("-f") && !value.starts_with("--"))
                || (value.starts_with("-p") && !value.starts_with("--"))
                || matches!(flag, "--all-resources" | "--compatibility")
            {
                project.push(arg);
            } else if matches!(flag, "--dry-run" | "-h" | "--help") {
                continue;
            } else if value == "--" || !value.starts_with('-') {
                break;
            } else {
                bail!(
                    "export DUBU_RPC_TRANSPORT when passing an unrecognized Compose project option"
                );
            }
        }
        Ok(project)
    }

    fn read_compose_settings(output: &[u8]) -> Result<(Option<String>, Option<String>)> {
        let mut transport = None;
        let mut level = None;
        for line in output.split(|byte| *byte == b'\n') {
            for (key, setting) in [
                (b"DUBU_RPC_TRANSPORT=".as_slice(), &mut transport),
                (b"DUBU_USB4_SELINUX_LEVEL=".as_slice(), &mut level),
            ] {
                if let Some(value) = line.strip_prefix(key) {
                    ensure!(
                        setting.is_none(),
                        "Compose returned ambiguous transport settings"
                    );
                    *setting = Some(
                        std::str::from_utf8(value)?
                            .trim_end_matches('\r')
                            .to_owned(),
                    );
                }
            }
        }
        Ok((transport, level))
    }

    fn valid_level(level: &str) -> bool {
        let Some((first, second)) = level
            .strip_prefix("s0:c")
            .and_then(|value| value.split_once(",c"))
        else {
            return false;
        };
        [first, second]
            .iter()
            .all(|value| !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()))
    }

    fn compose(root: &Path, args: &[OsString]) -> Result<()> {
        let render = render_path(&setting("RENDER_DEVICE", "/dev/dri/renderD128"))?;
        let kfd = device_group(Path::new("/dev/kfd"))?;
        let render = device_group(&render)?;
        let mut command = Command::new("docker");
        command
            .arg("compose")
            .arg("-f")
            .arg(root.join("compose.yaml"))
            .env("KFD_GID", kfd.to_string())
            .env("RENDER_GID", render.to_string());
        if kfd != render {
            command.arg("-f").arg(root.join("compose.gpu-groups.yaml"));
        }
        let transport = env::var("DUBU_RPC_TRANSPORT").ok();
        let level = env::var("DUBU_USB4_SELINUX_LEVEL").ok();
        let (transport, level) =
            if transport.is_none() || (transport.as_deref() == Some("usb4") && level.is_none()) {
                let mut probe = Command::new(command.get_program());
                probe.args(command.get_args()).envs(
                    command
                        .get_envs()
                        .filter_map(|(key, value)| value.map(|v| (key, v))),
                );
                let output = probe
                    .args(compose_options(args)?)
                    .args(["config", "--environment"])
                    .stdin(Stdio::null())
                    .stderr(Stdio::null())
                    .output()
                    .context("resolve Compose settings")?;
                ensure!(
                    output.status.success(),
                    "could not resolve Compose transport settings"
                );
                let (resolved_transport, resolved_level) = read_compose_settings(&output.stdout)?;
                (transport.or(resolved_transport), level.or(resolved_level))
            } else {
                (transport, level)
            };
        let transport = Transport::parse(transport.as_deref().unwrap_or_default())?;
        command.env("DUBU_RPC_TRANSPORT", transport.name());
        if transport != Transport::Local {
            command.arg("-f").arg(root.join("compose.cluster.yaml"));
        }
        if transport == Transport::Usb4 {
            command.arg("-f").arg(root.join("compose.usb4.yaml"));
            if let Some(level) = level.filter(|value| !value.is_empty()) {
                ensure!(
                    valid_level(&level),
                    "set DUBU_USB4_SELINUX_LEVEL to the running sidecar MCS level"
                );
                command
                    .arg("-f")
                    .arg(root.join("compose.usb4.selinux.yaml"))
                    .env("DUBU_USB4_SELINUX_LEVEL", level);
            }
        }
        Err(command.args(args).exec().into())
    }

    fn preflight(args: &[OsString]) -> Result<()> {
        let write_ttm = args.len() == 1 && args[0] == "--write-ttm";
        ensure!(
            args.is_empty() || write_ttm,
            "usage: dubu-deploy host-setup [--write-ttm]"
        );
        let render = render_path(&setting("RENDER_DEVICE", "/dev/dri/renderD128"))?;
        let kfd_gid = device_group(Path::new("/dev/kfd"))?;
        let render_gid = device_group(&render)?;
        let device = gpu_sysfs(&render)?;
        ensure!(
            fs::read_to_string(device.join("vendor"))?.trim() == "0x1002"
                && fs::read_link(device.join("driver"))?.file_name() == Some(OsStr::new("amdgpu")),
            "expected the AMD amdgpu driver"
        );
        let module = Command::new("modinfo")
            .args(["-n", "amdgpu"])
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
            .unwrap_or_default();
        ensure!(
            !module.contains("/updates/dkms/") && !module.contains("/extra/"),
            "use the distribution inbox amdgpu driver"
        );

        // SAFETY: sysconf only reads the current system page size.
        let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
        ensure!(page > 0, "invalid system page size");
        let memory = u128::from(memory_bytes()?);
        let gtt = u128::from(gtt_bytes(&render)?);
        let target = memory * 88 / 100 / u128::from(page);
        let kernel = fs::read_to_string("/proc/sys/kernel/osrelease")?;
        println!(
            "Kernel {}\nGPU device {}\nInbox driver {module}",
            kernel.trim(),
            render.display()
        );
        println!("KFD_GID={kfd_gid}\nRENDER_GID={render_gid}");
        println!("GTT bytes {gtt}, {}% of OS-visible RAM", gtt * 100 / memory);
        println!("TTM pages_limit preview {target} ({page}-byte pages)");
        for node in topology(&render)? {
            for line in node.lines().filter(|line| {
                property(line, "gfx_target_version").is_some()
                    || property(line, "cwsr_size").is_some()
            }) {
                println!("{line}");
            }
        }
        for entry in fs::read_dir("/dev")? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().starts_with("tbstream") {
                println!("USB4STREAM device {}", entry.file_name().to_string_lossy());
            }
        }
        for tool in ["usb4-rdma-ctl", "usb4-rdma-daemon"] {
            match Command::new(tool).arg("doctor").status() {
                Ok(status) => {
                    ensure!(status.success(), "{tool} doctor failed");
                    break;
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        if write_ttm {
            write_policy(target)?;
        }
        Ok(())
    }

    fn write_policy(target: u128) -> Result<()> {
        ensure!(uid() == 0, "--write-ttm requires root");
        fs::File::open("/sys/module/ttm/parameters/pages_limit")?;
        for directory in ["/etc/modprobe.d", "/usr/lib/modprobe.d"] {
            let entries = match fs::read_dir(directory) {
                Ok(entries) => entries,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            for entry in entries {
                let path = entry?.path();
                if path.extension() == Some(OsStr::new("conf")) {
                    let text = fs::read_to_string(&path)?;
                    ensure!(
                        !text
                            .lines()
                            .any(|line| line.split_whitespace().take(2).eq(["options", "ttm"])),
                        "review the existing TTM policy in {}",
                        path.display()
                    );
                }
            }
        }
        let config = "/etc/modprobe.d/90-dubu-llm-ttm.conf";
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o644)
            .open(config)?;
        writeln!(file, "options ttm pages_limit={target}")?;
        file.sync_all()?;
        println!("Wrote {config}. Schedule initramfs regeneration and a reboot separately.");
        Ok(())
    }

    fn split_compose_root(args: &[OsString]) -> Result<(PathBuf, Vec<OsString>)> {
        let mut root: Option<PathBuf> = None;
        let mut rest = Vec::with_capacity(args.len());
        let mut i = 0;
        let mut in_project_opts = true;
        while i < args.len() {
            let arg = &args[i];
            if in_project_opts {
                if arg == "--root" {
                    let value = args.get(i + 1).context("missing directory after --root")?;
                    if root.is_some() {
                        bail!("--root specified more than once");
                    }
                    root = Some(PathBuf::from(value));
                    i += 2;
                    continue;
                }
                if let Some(value) = arg.to_str().and_then(|s| s.strip_prefix("--root=")) {
                    if value.is_empty() {
                        bail!("missing directory after --root=");
                    }
                    if root.is_some() {
                        bail!("--root specified more than once");
                    }
                    root = Some(PathBuf::from(value));
                    i += 1;
                    continue;
                }
                if matches!(
                    arg.to_str(),
                    Some(
                        "-f" | "--file"
                            | "-p"
                            | "--project-name"
                            | "--env-file"
                            | "--profile"
                            | "--project-directory"
                    )
                ) {
                    rest.push(arg.clone());
                    if let Some(next) = args.get(i + 1) {
                        rest.push(next.clone());
                        i += 2;
                        continue;
                    }
                    i += 1;
                    continue;
                }
                if !arg.to_str().is_some_and(|s| s.starts_with('-')) {
                    in_project_opts = false;
                }
            }
            rest.push(arg.clone());
            i += 1;
        }
        Ok((root.unwrap_or_else(|| PathBuf::from(".")), rest))
    }

    pub fn run() -> Result<()> {
        let args = env::args_os().skip(1).collect::<Vec<_>>();
        match args.first().and_then(|value| value.to_str()) {
            Some("compose") => {
                let (root, rest) = split_compose_root(&args[1..])?;
                compose(&root, &rest)
            }
            Some("host-setup") => preflight(&args[1..]),
            _ => bail!(
                "usage: dubu-deploy compose [--root DIR] [COMPOSE_ARGS...] | host-setup [--write-ttm]"
            ),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn split_compose_root_accepts_before_and_after_env_file() -> Result<()> {
            let before = [
                "--root",
                "deploy/compose",
                "--env-file",
                "app/.env",
                "--profile",
                "head",
                "up",
                "-d",
            ]
            .map(OsString::from);
            let (root, rest) = split_compose_root(&before)?;
            assert_eq!(root, PathBuf::from("deploy/compose"));
            assert_eq!(
                rest,
                ["--env-file", "app/.env", "--profile", "head", "up", "-d"]
                    .map(OsString::from)
                    .to_vec()
            );

            let after = [
                "--env-file",
                "app/.env",
                "--root=deploy/compose",
                "--profile",
                "head",
                "up",
                "-d",
            ]
            .map(OsString::from);
            let (root2, rest2) = split_compose_root(&after)?;
            assert_eq!(root2, PathBuf::from("deploy/compose"));
            assert_eq!(rest2, rest);

            let omitted = ["--profile", "head", "ps"].map(OsString::from);
            let (root3, rest3) = split_compose_root(&omitted)?;
            assert_eq!(root3, PathBuf::from("."));
            assert_eq!(rest3, omitted.to_vec());

            assert!(split_compose_root(&["--root".into()]).is_err());
            assert!(split_compose_root(&["--root=".into()]).is_err());
            assert!(
                split_compose_root(&["--root", "a", "--root", "b"].map(OsString::from)).is_err()
            );
            Ok(())
        }

        #[test]
        fn compose_probes_project_args_only() -> Result<()> {
            let args = [
                "-p",
                "dubu",
                "--env-file=config.env",
                "--profile",
                "head",
                "run",
                "--env-file",
                "container.env",
            ]
            .map(OsString::from);
            assert_eq!(compose_options(&args)?, &args[..5]);
            assert!(compose_options(&["-f".into(), "-".into()]).is_err());
            let (transport, level) = read_compose_settings(
                b"DUBU_RPC_TRANSPORT=usb4\nHF_TOKEN=private\nDUBU_USB4_SELINUX_LEVEL=s0:c1,c2\n",
            )?;
            assert_eq!(transport.as_deref(), Some("usb4"));
            assert!(level.as_deref().is_some_and(valid_level));
            assert!(!valid_level("s0:c1,c2 extra"));
            Ok(())
        }
    }
}

#[cfg(target_os = "linux")]
fn main() -> std::process::ExitCode {
    if let Err(error) = host::run() {
        eprintln!("dubu-deploy: {error:#}");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("dubu-deploy requires Linux");
    std::process::exit(1);
}
