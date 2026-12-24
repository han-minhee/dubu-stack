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
        summary: 'Run Qwen4, Gemma 4, Muse Glimmer, NemoChonk, and DeepSeek V4.1 Flash.',
      },
      {
        slug: 'why-dubu',
        label: 'Why dubu-stack',
        summary: 'Compare dubu-stack with llama.cpp, vLLM, and MLX.',
      },
      {
        slug: 'quantization',
        label: 'Quantization',
        summary: 'Row-Quad formats, UE5M3 scales, FWHT-32, and rotated KV.',
      },
      {
        slug: 'formats',
        label: 'Formats',
        summary: 'GGUF, .dubu layout, and KV cache flags.',
      },
    ],
  },
  {
    title: 'Hardware and scaling',
    items: [
      {
        slug: 'systems',
        label: 'Tested systems',
        summary: 'Verified AMD, Apple, Intel, and Qualcomm builds.',
      },
      {
        slug: 'usb4',
        label: 'Multi-node USB4',
        summary: 'Split a model across USB4 hosts.',
      },
    ],
  },
];
