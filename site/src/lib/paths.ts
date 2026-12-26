export const SITE_META = {
  name: 'dubu-stack',
  tagline: 'One stack for all inference — pure Rust, CubeCL kernels, UMA quantization, and N-tier hardware & clusters.',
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
