"""Exercise the Bash launcher without Docker or GPU devices."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BASH = (str(Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe")
        if os.name == "nt" else shutil.which("bash"))

DOCKER = '''#!/bin/bash
if [[ ${@: -2} == "config --environment" ]]; then
    printf '%s\\n' "$@" > "$TRACE/probe"
    if [[ -n $MOCK_RESOLUTION_ERROR ]]; then exit 4; fi
    printf '%s\\n' "HALO_RPC_TRANSPORT=${HALO_RPC_TRANSPORT-${MOCK_TRANSPORT}}"
    printf '%s\\n' "HALO_USB4_SELINUX_LEVEL=${HALO_USB4_SELINUX_LEVEL-${MOCK_LEVEL}}"
    printf '%s\\n' 'UNRELATED=private test setting'
else
    printf '%s\\n' "$@" > "$TRACE/final"
    printf '%s\\n' "$HALO_RPC_TRANSPORT" "$HALO_USB4_SELINUX_LEVEL" > "$TRACE/selection"
fi
'''


@unittest.skipUnless(BASH and Path(BASH).is_file(), "a local Bash is required")
class ComposeLauncherTests(unittest.TestCase):
    def run_launcher(self, args, **settings):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mocked = root / "bin"
            mocked.mkdir()
            launcher = mocked / "halo-compose.sh"
            original = (ROOT / "bin/halo-compose.sh").read_bytes().replace(b"\r\n", b"\n")
            guard = b"[[ -c /dev/kfd && -c $render ]]"
            self.assertEqual(original.count(guard), 1)
            launcher.write_bytes(original.replace(guard, b":"))
            (mocked / "docker").write_bytes(DOCKER.encode())
            (mocked / "stat").write_bytes(b'#!/bin/bash\ncase ${@: -1} in /dev/kfd) echo 109 ;; *) echo 110 ;; esac\n')
            for path in mocked.iterdir():
                path.chmod(0o755)
            env = {key: val for key, val in os.environ.items()
                   if key not in ("HALO_RPC_TRANSPORT", "HALO_USB4_SELINUX_LEVEL", "MOCK_TRANSPORT", "MOCK_LEVEL",
                                  "MOCK_RESOLUTION_ERROR", "TRACE", "BASH_ENV")}
            env.update(settings, TRACE=root.as_posix())
            command = [BASH, "-c", 'export PATH="$PWD/bin:$PATH"; . "$@"', "halo-compose-test", launcher.as_posix(), *args]
            result = subprocess.run(command, cwd=root, env=env,
                                    capture_output=True, text=True, timeout=10)
            read = lambda name: (root / name).read_text().splitlines() if (root / name).exists() else None
            return result, read("probe"), read("final"), read("selection")

    def test_compose_dotenv_usb4_and_selinux_select_matching_overlays(self):
        result, probe, final, settings = self.run_launcher(["--profile", "worker", "up", "-d"],
            MOCK_TRANSPORT="usb4", MOCK_LEVEL="s0:c123,c456")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(probe[-4:], ["--profile", "worker", "config", "--environment"])
        for name in ("compose.gpu-groups.yaml", "compose.usb4.yaml", "compose.usb4.selinux.yaml"):
            self.assertTrue(any(arg.endswith(name) for arg in final))
        self.assertEqual(settings, ["usb4", "s0:c123,c456"])
        self.assertNotIn("private test setting", result.stdout + result.stderr)

    def test_ordered_env_files_and_project_directory_are_forwarded_only_before_subcommand(self):
        options = ["-p", "candidate", "--env-file", "first path.env", "--env-file=second path.env",
                   "--project-directory", "private dir"]
        tail = ["run", "head", "shell", "--env-file", "inside-container.env"]
        result, probe, final, settings = self.run_launcher(options + tail, MOCK_TRANSPORT="usb4")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(probe[-(len(options) + 2):], options + ["config", "--environment"])
        self.assertEqual(final[-(len(options) + len(tail)):], options + tail)
        self.assertTrue(any(arg.endswith("compose.usb4.yaml") for arg in final))
        self.assertFalse(any(arg.endswith("compose.usb4.selinux.yaml") for arg in final))
        self.assertEqual(settings, ["usb4", ""])

    def test_local_default_and_explicit_tcp_keep_usb4_overlays_out(self):
        result, probe, final, settings = self.run_launcher(["up", "-d"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(probe)
        self.assertEqual(settings, ["local", ""])
        self.assertFalse(any("compose.usb4" in arg for arg in final))
        result, probe, final, settings = self.run_launcher(["up", "-d"], HALO_RPC_TRANSPORT="tcp", MOCK_TRANSPORT="usb4")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(probe)
        self.assertEqual(settings, ["tcp", ""])
        self.assertFalse(any("compose.usb4" in arg for arg in final))

    def test_unresolved_settings_and_invalid_mcs_stop_before_launch(self):
        for settings, fragment in (({"MOCK_RESOLUTION_ERROR": "1"}, "Could not resolve"),
                                   ({"MOCK_TRANSPORT": "typo"}, "Set HALO_RPC_TRANSPORT"),
                                   ({"MOCK_TRANSPORT": "usb4", "MOCK_LEVEL": "invalid"}, "sidecar MCS level")):
            with self.subTest(settings=settings):
                result, _, final, _ = self.run_launcher(["up", "-d"], **settings)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(fragment, result.stderr)
                self.assertIsNone(final)

    def test_stdin_compose_file_requires_explicit_transport_to_avoid_consuming_input(self):
        args = ["-f", "-", "up", "-d"]
        result, probe, final, _ = self.run_launcher(args)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Compose file from stdin", result.stderr)
        self.assertIsNone(probe)
        self.assertIsNone(final)
        result, probe, final, _ = self.run_launcher(args, HALO_RPC_TRANSPORT="local")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(probe)
        self.assertEqual(final[-len(args):], args)


if __name__ == "__main__":
    unittest.main()
