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
    title: 'Get started',
    items: [
      {
        slug: 'setup',
        label: 'Easy setup and Hugging Face',
        summary: 'Install scripts, dubu init, dubu pull, dubu up, and Hugging Face hosting.',
      },
      {
        slug: 'quickstart',
        label: 'Local quickstart',
        summary: 'Run Qwen3-0.6B locally with automatic or manual SHA-256 verification.',
      },
      {
        slug: 'architecture',
        label: 'Workspace architecture',
        summary: 'Crate ownership, HTTP endpoints, media routing, and transports.',
      },
    ],
  },
  {
    title: 'Engine and hardware',
    items: [
      {
        slug: 'engine/device-matrix',
        label: 'Hardware and cluster matrix',
        summary: 'Supported GPUs, NPUs, memory budgets, and multi-node scheduling.',
      },
      {
        slug: 'engine/targets',
        label: 'Hardware targets',
        summary: 'Backend feature builds and measured UMA roofline baselines.',
      },
      {
        slug: 'engine/architecture',
        label: 'Shared-memory engine',
        summary: 'Weight repacking, paged KV cache, and packed MoE kernels.',
      },
      {
        slug: 'engine/configuration',
        label: 'Stack configuration',
        summary: 'Hardware defaults, config.json, environment variables, and CLI flags.',
      },
      {
        slug: 'engine/npu',
        label: 'NPU offloading',
        summary: 'Speculative drafting and prefill offload on Hexagon, XDNA, Intel NPU, and ANE.',
      },
      {
        slug: 'engine/quantization-research',
        label: 'Quantization notes',
        summary: 'UMA quantization formats, U_PROG24, U_SPQ3, and bit-packing tradeoffs.',
      },
      {
        slug: 'engine/benchmark-pipeline',
        label: 'Benchmark pipeline',
        summary: 'Latency goodput, KLD fidelity, RULER retrieval, and Pareto gates.',
      },
    ],
  },
  {
    title: 'Serving and clusters',
    items: [
      {
        slug: 'deployment',
        label: 'Linux appliance',
        summary: 'Docker Compose appliance with Pingap TLS and staged models.',
      },
      {
        slug: 'usb4',
        label: 'Two hosts over USB4',
        summary: 'Cross-OS USB4-IP and Linux usb4-rdma layer splitting.',
      },
      {
        slug: 'qwen4-replicas',
        label: 'Qwen4 Q8 replicas',
        summary: '1M-context Q8 replicas behind a single authenticated ingress.',
      },
      {
        slug: 'engine/quad-model-strix-halo-serving',
        label: 'Quad-model Strix Halo',
        summary: 'Multi-model serving reference on Strix Halo.',
      },
      {
        slug: 'engine/minimax-m31-flash-optimization',
        label: 'MiniMax M3.1 Flash',
        summary: 'Cluster tuning and quantization notes for MiniMax M3.1 Flash.',
      },
    ],
  },
  {
    title: 'Media and release',
    items: [
      {
        slug: 'media/pipeline',
        label: 'Media, audio, and video',
        summary: 'ComfyUI image, video, TTS, and STT orchestration in dubu-media.',
      },
      {
        slug: 'media/compliance',
        label: 'Model compliance',
        summary: 'Upstream model licenses and workflow provenance.',
      },
      {
        slug: 'heretic',
        label: 'Heretic calibration',
        summary: 'Over-refusal calibration study prep and evaluation.',
      },
      {
        slug: 'release',
        label: 'Release checklist',
        summary: 'Workspace checks, container digests, and GitHub Pages publishing.',
      },
    ],
  },
];
