from __future__ import annotations

import hashlib
import unittest

from unsown_image.workflows import (
    build_krea2_workflow,
    build_minimax_h3_workflow,
    build_wan22_ti2v_workflow,
    krea2_workflow_sha256,
    minimax_h3_sidecar,
)


class WorkflowsTest(unittest.TestCase):
    def test_krea2_base_and_lora_workflows(self) -> None:
        self.assertEqual(len(krea2_workflow_sha256()), 64)
        base = build_krea2_workflow("A quiet room", width=1472, height=1104, seed=99)
        self.assertEqual(base["sampler"]["inputs"]["model"], ["unet", 0])
        self.assertEqual(base["latent"]["inputs"]["width"], 1472)
        self.assertNotIn("lora", base)

        styled = build_krea2_workflow(
            "Purple retro anime style. Train at dusk",
            width=1536,
            height=1024,
            seed=123,
            lora_file="krea2_retroanime.safetensors",
            lora_strength=1.0,
        )
        self.assertEqual(styled["lora"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(styled["lora"]["inputs"]["lora_name"], "krea2_retroanime.safetensors")
        self.assertEqual(styled["sampler"]["inputs"]["model"], ["lora", 0])

    def test_minimax_h3_cover_and_portrait_validation(self) -> None:
        cover = build_minimax_h3_workflow("Woodcut cover of a whale", kind="cover", seed=42)
        self.assertEqual(cover["4"]["inputs"]["width"], 1536)
        self.assertEqual(cover["4"]["inputs"]["height"], 1152)
        self.assertEqual(cover["6"]["inputs"]["steps"], 6)

        with self.assertRaises(ValueError):
            build_minimax_h3_workflow("Cover", kind="cover", reference_image="ref.png")

        with self.assertRaises(ValueError):
            build_minimax_h3_workflow("Portrait without marker", kind="portrait", reference_image="ref.png")

        portrait = build_minimax_h3_workflow(
            "Woodcut portrait of <Picture 1>",
            kind="portrait",
            seed=7,
            reference_image="uploaded_ref.jpg",
        )
        self.assertEqual(portrait["9"]["inputs"]["image"], "uploaded_ref.jpg")
        self.assertEqual(portrait["4"]["inputs"]["width"], 1152)
        self.assertEqual(portrait["4"]["inputs"]["height"], 1536)

    def test_minimax_h3_sidecar_matches_flowy_contract(self) -> None:
        raw = b"\x89PNG\r\n\x1a\n" + b"payload"
        sidecar = minimax_h3_sidecar(
            item_id="moby_dick",
            kind="covers",
            variant=1,
            prompt="Woodcut whale",
            width=1536,
            height=1152,
            seed=42,
            raw_png_bytes=raw,
            prompt_id="pid-1",
        )
        self.assertEqual(sidecar["model"], "minimax-h3-image")
        self.assertEqual(sidecar["negative_prompt"], "")
        self.assertEqual(sidecar["steps"], 6)
        self.assertEqual(sidecar["cfg"], 1)
        self.assertEqual(sidecar["sampler"], "euler")
        self.assertEqual(sidecar["scheduler"], "simple")
        self.assertEqual(sidecar["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(
            set(sidecar["files"]),
            {"diffusion", "clip", "vae"},
        )
        self.assertEqual(
            set(sidecar["file_sha256s"]),
            {"diffusion", "clip", "vae"},
        )

    def test_wan22_ti2v_5b_t2v_and_i2v_workflows(self) -> None:
        t2v = build_wan22_ti2v_workflow("A lighthouse in fog", width=1280, height=704, frames=121, seed=7)
        self.assertEqual(t2v["latent"]["class_type"], "EmptyHunyuanLatentVideo")
        self.assertEqual(t2v["latent"]["inputs"]["length"], 121)
        self.assertEqual(t2v["decode"]["class_type"], "VAEDecodeTiled")

        i2v = build_wan22_ti2v_workflow(
            "Waves roll toward shore",
            width=832,
            height=480,
            frames=81,
            reference_image="start.png",
        )
        self.assertEqual(i2v["latent"]["class_type"], "Wan22ImageToVideoLatent")
        self.assertEqual(i2v["reference"]["inputs"]["image"], "start.png")

        with self.assertRaises(ValueError):
            build_wan22_ti2v_workflow("Bad frames", frames=120)


if __name__ == "__main__":
    unittest.main()
