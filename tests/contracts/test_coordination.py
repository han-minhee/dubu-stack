"""Check the installed Image reader against the appliance's coordination fixture."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dubu_image.admission import AdmissionGovernor, AdmissionPolicy


FIXTURE = Path(__file__).resolve().parents[2] / "llm/tests/fixtures/coordination-v1.json"


class CoordinationContractTest(unittest.TestCase):
    def test_yield_with_live_appliance_state_and_ignore_stale_state(self):
        published = json.loads(FIXTURE.read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            status = Path(directory) / "coordination.json"
            policy = AdmissionPolicy(llm_coord_file=status)
            current = published["updated_at_ms"] / 1000 + 1

            def governor(now):
                return AdmissionGovernor(policy, now_fn=lambda: now)

            self.assertFalse(governor(current).should_yield_to_llm("P2_image", waited_s=0))
            status.write_bytes(FIXTURE.read_bytes())
            self.assertTrue(governor(current).should_yield_to_llm("P2_image", waited_s=0))
            self.assertFalse(governor(current + policy.llm_coord_stale_s).should_yield_to_llm("P2_image", waited_s=0))
