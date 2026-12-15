export interface DocNavItem {
  slug: string;
  label: string;
  summary?: string;
}

export interface DocNavSection {
  title: string;
  items: DocNavItem[];
}

export const DOCS_NAV: DocNavSection[] = [
  {
    title: 'Get Started',
    items: [
      {
        slug: 'setup',
        label: 'Easy Setup & Hugging Face',
        summary: 'Bootstrap scripts, dubu init, dubu pull, dubu up, and self-hosted Hugging Face model catalogs.',
      },
      {
        slug: 'quickstart',
        label: 'Local Quickstart',
        summary: 'Run Qwen3-0.6B locally with automatic verification or manual cargo build.',
      },
      {
        slug: 'architecture',
        label: 'Workspace Architecture',
        summary: 'Crate ownership, OpenAI-compatible serving, media routing, and transport layers.',
      },
    ],
  },
  {
    title: 'Engine & Hardware',
    items: [
      {
        slug: 'engine/device-matrix',
        label: 'Hardware & Cluster Matrix',
        summary: 'Supported UMA GPUs, NPUs, memory tiers, and heterogeneous multi-node scheduling.',
      },
      {
        slug: 'engine/targets',
        label: 'Hardware Targets',
        summary: 'Primary hardware targets, backend cargo feature builds, and measured UMA roofline baselines.',
      },
      {
        slug: 'engine/architecture',
        label: 'Inference on Shared Memory',
        summary: 'Zero-copy weight repacking, paged KV cache, and packed MoE kernels.',
      },
      {
        slug: 'engine/configuration',
        label: 'Stack Configuration',
        summary: 'Layered hardware defaults, config.json, DUBU_* env vars, and CLI overrides.',
      },
      {
        slug: 'engine/npu',
        label: 'NPU Offloading on UMA',
        summary: 'Speculative drafting and compute-bound prefill on Hexagon, XDNA, Intel NPU, and ANE.',
      },
      {
        slug: 'engine/quantization-research',
        label: 'Quantization Research',
        summary: 'UMA-native formats, U_PROG24, U_SPQ3, and bit-packing tradeoffs.',
      },
      {
        slug: 'engine/benchmark-pipeline',
        label: 'Benchmark Pipeline',
        summary: '4-tier performance, KLD fidelity, RULER long-context, and Pareto gates.',
      },
    ],
  },
  {
    title: 'Serving & Clusters',
    items: [
      {
        slug: 'deployment',
        label: 'Linux Appliance',
        summary: 'Hardened Docker Compose appliance with Pingap TLS and model staging.',
      },
      {
        slug: 'usb4',
        label: 'Multi-Host USB4',
        summary: 'Cross-OS USB4-IP and Linux usb4-rdma layer splitting over Thunderbolt/USB4 cables.',
      },
      {
        slug: 'qwen4-replicas',
        label: 'Qwen4 Q8 Replicas',
        summary: '1M-context Q8 replicas behind a single authenticated ingress.',
      },
      {
        slug: 'engine/quad-model-strix-halo-serving',
        label: 'Quad-Model Strix Halo',
        summary: 'Serving reference and benchmark baselines on Strix Halo clusters.',
      },
      {
        slug: 'engine/minimax-m31-flash-optimization',
        label: 'MiniMax-M3.1-Flash',
        summary: 'Cluster optimization and quantization notes for MiniMax M3.1 Flash.',
      },
    ],
  },
  {
    title: 'Media, Safety & Release',
    items: [
      {
        slug: 'media/pipeline',
        label: 'Media, Audio & Video',
        summary: 'Prioritized ComfyUI image, video, TTS, and STT orchestration in dubu-media.',
      },
      {
        slug: 'media/compliance',
        label: 'Model & Workflow Compliance',
        summary: 'Upstream model licenses and workflow provenance.',
      },
      {
        slug: 'heretic',
        label: 'Heretic Calibration',
        summary: 'Over-refusal calibration study preparation and verification.',
      },
      {
        slug: 'release',
        label: 'Release Checklist',
        summary: 'Workspace checks, signed GHCR digests, and GitHub Pages publishing.',
      },
    ],
  },
];
