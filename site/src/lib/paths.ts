export const SITE_META = {
  name: 'Dubu',
  korean: '두부',
  tagline: 'Pure-Rust inference and media serving on unified memory.',
  repoUrl: 'https://github.com/han-minhee/dubu-stack',
  hfCatalogRepo: 'han-minhee/dubu-catalog',
  hfCatalogUrl: 'https://huggingface.co/han-minhee/dubu-catalog',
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
