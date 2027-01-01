# Model sources and license review

Dubu's software licenses cover the engine. Model weights have separate terms.
The v0.1.0 software release ships engine code and catalog links. It excludes
bundled weights and hosted inference. Review those uses separately before
changing the distribution scope. Preserve the notices in each linked model
repository and check the archive contents before publishing.
The [native file index](../catalog/native-weights.json) records single-file
native weights across the twelve published model repositories. Quantization changes the upstream model files.

| Model | Tiers | Source and terms | Local overlay |
| --- | --- | --- | --- |
| Gemma 4 31B | 20gb, 28gb | [Google metadata](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) declares Apache 2.0 | Use the [standard Apache text](../catalog/cards/gemma-4-31b-it-DUBU/LICENSE). The pinned tree has no separate LICENSE. |
| Muse Glimmer 1.5 | 20gb, 28gb, 42gb | [Meta license](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/LICENSE) | Restore the pinned Apache license verbatim. |
| Qwen4 35B | 20gb, 42gb | [Qwen license](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE) | The Apache license matches the upstream file. Retain it. |
| NemoChonk Nano 95B A7B Preview | 42gb, 56gb | [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07/LICENSE.md) | The license matches upstream. Retain the attribution and permission notice. Review sections 2 and 3 before deployment. |
| NemoChonk Flash 422B A24B Preview | 180gb, 200gb-2node | [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/5941d164b2d55751022d52304750b9878eafac29/LICENSE.md) | Retain the attribution and permission notice. Review sections 2 and 3 before deployment. |
| DeepSeek V4.1 Flash 1214 | 200gb-2node | [MIT License](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/LICENSE) | Retain the upstream MIT license notice. |
| Hy4.1 Flash | 84gb | [Tencent Hy License, Version 1.0](https://huggingface.co/tencent/Hy4.1-flash-INT4/blob/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/LICENSE) | Retain the upstream license verbatim. Review Section 10 commercial terms for large MaaS deployments. |
| Ling-3.3-flash | 200gb-2node | [inclusionAI metadata](https://huggingface.co/inclusionAI/Ling-3.3-flash/tree/dc830a57e4d00d675978946b7a48f33115a6af6c) declares MIT | The pinned tree has no separate LICENSE file. Retain attribution and verify terms before redistribution. |
| Qwen4 35B A3B Uncensored | 20gb, 42gb | [OpenUncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/tree/4bca3b992a93299a11376a709667af8681d673f7) (derived from Qwen4 35B A3B) declares Apache 2.0 | Retain the upstream Apache 2.0 license notice. |
| Muse Glimmer 1.5 30B Uncensored | 20gb, 28gb, 42gb | [OpenUncensored](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/tree/efcdce88c6f18667ce7e03fc3b03a910c06586ef) (derived from Muse Glimmer 1.5 30B) declares Apache 2.0 | Retain the pinned Apache 2.0 license verbatim. |
| NemoChonk Nano 95B A7B Uncensored | 42gb, 56gb | [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/e8f8f8e19d6f05dd78541d4a5ab81e3bfd7517fb) (Mistral 5 Ecosystem Open-Weight License) | Retain `LICENSE.md` verbatim. Review sections 2 and 3 before deployment. |
| DeepSeek V4.1 Flash 1214 Uncensored | 200gb-2node | [OpenUncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored/tree/2d1d634fd464e987ab41fbe4ce073468192d064b) (derived from DeepSeek V4.1 Flash 1214) declares MIT | Retain the upstream MIT license notice. |
| TinyASR (`en-ru-uk`) | media lock | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239) declares Apache 2.0 | Retain the upstream Apache 2.0 license notice. |
| GroovaMusic | media lock | [inclusionAI/GroovaMusic](https://huggingface.co/inclusionAI/GroovaMusic/tree/51f5abf61b1aacc19c25e210f2d915931224c577) (`groovamusic-academic-research-license`) | Academic research terms only; review `LICENSE.txt` before commercial use. |
| LLaDA3.0-Live | media lock | [inclusionAI/LLaDA3.0-Live](https://huggingface.co/inclusionAI/LLaDA3.0-Live/tree/b084919936022d849b9405ed1f2bdbe54efb313f) declares Apache 2.0 | Retain `LEGAL.md` and Apache 2.0 notices. |
| Fish Audio Drama 3 | media lock | [fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3/tree/9718202c34c295af2c12a665b715f2669797a2c3) (`fish-audio-community-license`) | Retain upstream `LICENSE`; review community license terms before commercial use. |
| ByteDance DreamLite2 (`base`, `mobile`) | media lock | [ByteDance/DreamLite2](https://huggingface.co/ByteDance/DreamLite2/tree/416e6f2ef2136514d7bd036157ce6c31ea2767e6) (`CC-BY-NC-4.0`) | Non-commercial use only under CC BY-NC 4.0. |

Gemma and Muse previously carried Qwen's attribution in the example appendix.
The [Gemma](https://huggingface.co/dubu-stack/gemma-4-31b-it-DUBU/commit/e617a867899caecd9cad9588c674429c7566301a)
and [Muse](https://huggingface.co/dubu-stack/Muse-Glimmer-1.5-30B-DUBU/commit/073591a9d92e1f00180512934759818905cb3a8f)
updates corrected those licenses. The [Qwen](https://huggingface.co/dubu-stack/Qwen4-35B-A3B-DUBU/commit/175f63b4215e42169b6dbc50d121a2fc861ebcd3)
and [NemoChonk](https://huggingface.co/dubu-stack/NemoChonk-Nano-95B-A7B-Preview-DUBU/commit/ac3b9ebb6f99ac220e13aa931c9a91a42be45ca7)
updates changed only cards and checksum lists. The catalog pins the original
weight revisions. Check the current card separately for evaluation updates.

Before distributing, compare the destination heads with the reviewed revisions.
Preserve all unrelated files, attribution and notices. Check the terms for the
intended deployment, particularly model services and revenue thresholds under
Mistral's license. Verify anonymous access to the exact selected files and
catalog after the approved visibility change. This review records file
provenance and does not grant permission to redistribute.
