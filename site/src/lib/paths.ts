export const SITE_META = {
  name: 'dubu-stack',
  tagline: 'Topology-aware, multi-tier AI inference built for Strix Halo, Mac, and iGPUs, with a unified backend for all hardware.',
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
