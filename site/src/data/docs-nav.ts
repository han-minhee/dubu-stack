import { SITE_META, withBase } from '../lib/paths';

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
        label: 'Install',
        summary: 'Install dubu, run first-launch setup, and pull a model.',
      },
      {
        slug: 'why-dubu',
        label: 'Why dubu-stack',
        summary: 'Compare dubu-stack with llama.cpp, vLLM, and MLX.',
      },
      {
        slug: 'serving',
        label: 'Serve models',
        summary: 'OpenAI APIs, Router Mode, chat reasoning, and gateway routing.',
      },
      {
        slug: 'quantization',
        label: 'Quantization',
        summary: 'Row-Quad formats, UE5M3 scales, FWHT-32, and rotated KV.',
      },
      {
        slug: 'formats',
        label: 'Formats',
        summary: 'GGUF, .dubu layout, sidecars, and KV cache flags.',
      },
    ],
  },
  {
    title: 'Deploy and scale',
    items: [
      {
        slug: 'deployment',
        label: 'Deploy appliance',
        summary: 'Docker Compose appliance with Pingap TLS, secrets, and two-node overlays.',
      },
      {
        slug: 'usb4',
        label: 'Multi-node USB4',
        summary: 'Split a model across USB4 hosts using usb4-ip or usb4-rdma.',
      },
      {
        slug: 'media/pipeline',
        label: 'Media and audio',
        summary: 'ComfyUI image, video, TTS, and STT orchestration in pure Rust.',
      },
      {
        slug: 'media/magi2',
        label: 'MAGI-2 audio-video',
        summary: 'Native MAGI-2 DiT, TurboVAED, EAR_VAE-44k, and W8A8/FP8 media pipelines.',
      },
    ],
  },
  {
    title: 'Hardware and architecture',
    items: [
      {
        slug: 'systems',
        label: 'Tested systems',
        summary: 'Verified AMD, Apple, NVIDIA, Intel, and Snapdragon builds.',
      },
      {
        slug: 'architecture',
        label: 'Architecture',
        summary: 'Topology graph, budget ledger, residency engine, and serving stack.',
      },
      {
        slug: 'engine/configuration',
        label: 'Stack configuration',
        summary: 'Layered TOML, env, and CLI settings with hardware-tier defaults.',
      },
      {
        slug: 'engine/device-matrix',
        label: 'Device matrix',
        summary: 'GPU, NPU, memory reserve, and heterogeneous cluster optimization matrix.',
      },
      {
        slug: 'engine/npu',
        label: 'NPU offloading',
        summary: 'On-die NPUs, zero-copy handoff, CPU MoE, autotune v3, and ABI plugins.',
      },
      {
        slug: 'engine/android',
        label: 'Android (Snapdragon 8)',
        summary: 'Cross-build dubu for Snapdragon 8 Elite (Adreno 830, Android 15 / API 35).',
      },
    ],
  },
];

export const QUICK_JUMP_SLUGS = [
  'setup',
  'serving',
  'quantization',
  'deployment',
  'usb4',
  'engine/configuration',
] as const;

export const DOCS_REPO_META = {
  repoUrl: SITE_META.repoUrl,
  docsHome: withBase('/docs/'),
};
