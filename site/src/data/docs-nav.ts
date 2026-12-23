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
        summary: 'Install dubu and pull a model.',
      },
      {
        slug: 'serving',
        label: 'Serve models',
        summary: 'Run Qwen4, Gemma 4, Mistral 5 Nano, and DeepSeek V4.1 Flash.',
      },
      {
        slug: 'formats',
        label: 'Formats',
        summary: 'GGUF, quantizations, KV cache, and .dubu layout.',
      },
      {
        slug: 'why-dubu',
        label: 'Why dubu-stack',
        summary: 'UMA quantizations, rotated KV, and kernel tuning.',
      },
    ],
  },
  {
    title: 'Hardware & scaling',
    items: [
      {
        slug: 'systems',
        label: 'Tested systems',
        summary: 'Verified builds and throughput on four UMA systems.',
      },
      {
        slug: 'usb4',
        label: 'Multi-node USB4',
        summary: 'Run one model across two hosts over USB4.',
      },
    ],
  },
];
