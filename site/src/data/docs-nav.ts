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
        label: 'Install & setup',
        summary: 'Install dubu, verify GPU drivers, and pull models.',
      },
      {
        slug: 'serving',
        label: 'Serve models',
        summary: 'Serve Qwen4, Gemma 4, Mistral 5 Nano, and DeepSeek V4.1 Flash locally, over USB4, or with Docker.',
      },
      {
        slug: 'why-dubu',
        label: 'Why Dubu',
        summary: 'UMA quantizations, rotated KV cache, and kernel optimizations for integrated GPUs.',
      },
    ],
  },
  {
    title: 'Hardware & scaling',
    items: [
      {
        slug: 'systems',
        label: 'Tested systems',
        summary: 'Verified builds and throughput on Strix Halo, Radeon 890M, Apple M4, and Snapdragon X2.',
      },
      {
        slug: 'usb4',
        label: 'Multi-node USB4',
        summary: 'Split large models across two hosts over USB4-RDMA or cross-OS USB4-IP.',
      },
    ],
  },
];
