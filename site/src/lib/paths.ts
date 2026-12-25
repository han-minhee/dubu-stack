export const SITE_META = {
  name: 'dubu-stack',
  tagline: 'Pure-Rust local AI inference for AMD Strix Halo, Apple Silicon, NVIDIA CUDA, and integrated GPUs.',
  repoUrl: 'https://github.com/han-minhee/dubu-stack',
};

export function withBase(path: string): string {
  const base = import.meta.env.BASE_URL || '/';
  const cleanBase = base === '/' ? '' : `/${base.replace(/^\/+|\/+$/g, '')}`;
  if (!path || path === '/') {
    return cleanBase ? `${cleanBase}/` : '/';
  }
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${cleanBase}${normalized}`;
}
