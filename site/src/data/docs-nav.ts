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
        label: 'Setup',
        summary: 'Install dubu, pull GGUF models from Hugging Face, and start the server.',
      },
      {
        slug: 'quickstart',
        label: 'Quickstart',
        summary: 'Build from source and run Qwen3-0.6B locally.',
      },
      {
        slug: 'architecture',
        label: 'Architecture',
        summary: 'Crates, HTTP routes, media queues, and transports.',
      },
    ],
  },
  {
    title: 'Engine and hardware',
    items: [
      {
        slug: 'engine/device-matrix',
        label: 'Hardware matrix',
        summary: 'GPUs, NPUs, RAM limits, and multi-host support.',
      },
      {
        slug: 'engine/targets',
        label: 'Build targets',
        summary: 'Cargo feature flags and measured memory bandwidth.',
      },
      {
        slug: 'engine/architecture',
        label: 'Shared-memory engine',
        summary: 'Weight repacking, paged KV cache, and MoE kernels.',
      },
      {
        slug: 'engine/configuration',
        label: 'Configuration',
        summary: 'config.json, environment variables, and CLI flags.',
      },
      {
        slug: 'engine/npu',
        label: 'NPU offload',
        summary: 'Drafting and prefill on Hexagon, XDNA, Intel NPU, and ANE.',
      },
      {
        slug: 'engine/quantization-research',
        label: 'Quantization',
        summary: 'Quantization formats and bit-packing tradeoffs.',
      },
      {
        slug: 'engine/benchmark-pipeline',
        label: 'Benchmarks',
        summary: 'Latency, KLD drift, and retrieval checks.',
      },
      {
        slug: 'engine/peak-targets',
        label: 'Peak targets',
        summary: 'Theoretical roofline ceilings and optimization targets.',
      },
    ],
  },
  {
    title: 'Serving and clusters',
    items: [
      {
        slug: 'deployment',
        label: 'Linux appliance',
        summary: 'Docker Compose setup with Pingap TLS and staged models.',
      },
      {
        slug: 'usb4',
        label: 'Two hosts over USB4',
        summary: 'Split layers across machines over USB4-IP or usb4-rdma.',
      },
      {
        slug: 'qwen4-replicas',
        label: 'Qwen4 replicas',
        summary: 'Run multiple 1M-context Q8 replicas behind one proxy.',
      },
      {
        slug: 'engine/quad-model-strix-halo-serving',
        label: 'Quad-model Strix Halo',
        summary: 'Serve four models together on Strix Halo.',
      },
      {
        slug: 'engine/minimax-m31-flash-optimization',
        label: 'MiniMax M3.1 Flash',
        summary: 'Tuning and quantization notes for MiniMax M3.1 Flash.',
      },
    ],
  },
  {
    title: 'Media and release',
    items: [
      {
        slug: 'media/pipeline',
        label: 'Media and audio',
        summary: 'ComfyUI image, video, TTS, and STT queues.',
      },
      {
        slug: 'media/compliance',
        label: 'Model licenses',
        summary: 'Upstream model licenses and workflow credits.',
      },
      {
        slug: 'heretic',
        label: 'Heretic calibration',
        summary: 'Over-refusal study setup and scoring.',
      },
      {
        slug: 'release',
        label: 'Release checklist',
        summary: 'Workspace checks, image digests, and site publishing.',
      },
    ],
  },
];
