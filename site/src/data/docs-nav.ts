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
      {
        slug: 'why-dubu',
        label: 'Why Dubu',
        summary: 'How Dubu outperforms discrete-GPU stacks with UMA quantizations and kernels.',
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
        summary: 'Build flags and supported GPU backends.',
      },
      {
        slug: 'engine/architecture',
        label: 'How it works',
        summary: 'How Dubu runs models on integrated GPUs and shared memory.',
      },
      {
        slug: 'engine/configuration',
        label: 'Configuration',
        summary: 'config.json, environment variables, and CLI flags.',
      },
      {
        slug: 'engine/npu',
        label: 'NPU offload',
        summary: 'Optional NPU acceleration on supported laptops and desktops.',
      },
      {
        slug: 'engine/quantization-research',
        label: 'Quantization',
        summary: 'Smaller model formats to fit more in RAM.',
      },
      {
        slug: 'engine/benchmark-pipeline',
        label: 'Benchmarks',
        summary: 'Speed and output quality checks.',
      },
      {
        slug: 'engine/peak-targets',
        label: 'Peak targets',
        summary: 'Hardware speed ceilings and tuning notes.',
      },
    ],
  },
  {
    title: 'Serving and clusters',
    items: [
      {
        slug: 'deployment',
        label: 'Linux appliance',
        summary: 'Docker Compose setup for a self-hosted Linux server.',
      },
      {
        slug: 'usb4',
        label: 'Two hosts over USB4',
        summary: 'Connect two machines over USB4 to run larger models.',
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
