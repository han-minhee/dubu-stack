export const SITE_META = {
  name: 'Dubu',
  acronym: 'Distributed Unified Backend for UMA',
  korean: '두부',
  tagline: 'Local AI optimized for integrated GPUs.',
  repoUrl: 'https://github.com/han-minhee/dubu-stack',
  hfCatalogRepo: 'dubu-stack/catalog',
  hfCatalogUrl: 'https://huggingface.co/dubu-stack/catalog',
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
