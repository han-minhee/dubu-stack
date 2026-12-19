import { createMarkdownProcessor } from '@astrojs/markdown-remark';
import path from 'node:path';
import { remarkDocLinks } from './remark-doc-links.mjs';

let processorPromise: ReturnType<typeof createMarkdownProcessor> | null = null;

function getProcessor() {
  if (!processorPromise) {
    processorPromise = createMarkdownProcessor({
      shikiConfig: {
        themes: {
          light: 'github-light',
          dark: 'github-dark',
        },
        defaultColor: false,
      },
      remarkPlugins: [remarkDocLinks],
    });
  }
  return processorPromise;
}

function normalizeBase(base: string): string {
  const cleaned = (base ?? '/').trim();
  if (cleaned === '/' || cleaned === '') return '';
  return `/${cleaned.replace(/^\/+|\/+$/g, '')}`;
}

export function rewriteDocHtmlLinks(
  html: string,
  relInDocs: string,
  base: string,
  publishedSlugs?: ReadonlySet<string>,
): string {
  const basePrefix = normalizeBase(base);
  const githubBlobBase = 'https://github.com/han-minhee/dubu-stack/blob/main';
  const githubTreeBase = 'https://github.com/han-minhee/dubu-stack/tree/main';
  const docDirInRepo = path.posix.join('docs', path.posix.dirname(relInDocs.replaceAll('\\', '/')));

  const withHref = html.replace(/href="([^"]+)"/g, (full, rawUrl: string) => {
    const trimmed = rawUrl.trim();
    if (
      !trimmed ||
      trimmed.startsWith('#') ||
      trimmed.startsWith('/') ||
      trimmed.startsWith('http://') ||
      trimmed.startsWith('https://') ||
      trimmed.startsWith('mailto:')
    ) {
      return full;
    }

    const hashIdx = trimmed.indexOf('#');
    const urlPath = hashIdx >= 0 ? trimmed.slice(0, hashIdx) : trimmed;
    const hash = hashIdx >= 0 ? trimmed.slice(hashIdx) : '';
    if (!urlPath) return full;

    const normalized = path.posix.normalize(path.posix.join(docDirInRepo, urlPath));
    if (normalized.startsWith('docs/') && normalized.endsWith('.md')) {
      const slug = normalized.slice('docs/'.length, -3).toLowerCase();
      if (!publishedSlugs || publishedSlugs.has(slug)) {
        return `href="${basePrefix}/docs/${slug}/${hash}"`;
      }
      return `href="${githubBlobBase}/${normalized}${hash}"`;
    }

    const cleanRepoPath = normalized.replace(/^\.\//, '');
    if (!cleanRepoPath.startsWith('..')) {
      const ghBase = urlPath.endsWith('/') ? githubTreeBase : githubBlobBase;
      return `href="${ghBase}/${cleanRepoPath}${hash}"`;
    }
    return full;
  });

  return withHref.replaceAll('docs/assets/dubu-icon.svg', `${basePrefix}/dubu-icon.svg`);
}

export async function renderDocMarkdown(
  rawMarkdown: string,
  relInDocs: string,
  publishedSlugs?: ReadonlySet<string>,
) {
  const base = process.env.SITE_BASE ?? '/dubu-stack';
  const processor = await getProcessor();
  const result = await processor.render(rawMarkdown);
  return {
    html: rewriteDocHtmlLinks(result.code, relInDocs, base, publishedSlugs),
    headings: result.metadata.headings ?? [],
  };
}
