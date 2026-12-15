import type { CollectionEntry } from 'astro:content';
import { DOCS_NAV, type DocNavSection } from '../data/docs-nav';

export type DocEntry = CollectionEntry<'docs'>;

export interface ResolvedDoc {
  entry: DocEntry;
  slug: string;
  title: string;
  description: string;
  section: string;
  bodyWithoutH1: string;
  relInDocs: string;
  sourceRelPath: string;
}

export function normalizeDocSlug(id: string): string {
  return id.replace(/\.md$/i, '').replace(/\\/g, '/').toLowerCase();
}

export function extractTitle(body: string, fallbackSlug: string): string {
  const match = body.match(/^#\s+(.+?)\s*$/m);
  if (match?.[1]) {
    return match[1].replace(/`/g, '').trim();
  }
  const leaf = fallbackSlug.split('/').pop() ?? fallbackSlug;
  return leaf.replace(/[-_]/g, ' ');
}

export function extractDescription(body: string): string {
  const withoutH1 = stripLeadingH1(body);
  const lines = withoutH1.split(/\r?\n/);
  const para: string[] = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      if (para.length > 0) break;
      continue;
    }
    if (
      trimmed.startsWith('#') ||
      trimmed.startsWith('```') ||
      trimmed.startsWith('|') ||
      trimmed.startsWith('- ') ||
      trimmed.startsWith('* ')
    ) {
      if (para.length > 0) break;
      continue;
    }
    para.push(trimmed);
  }
  const plain = para
    .join(' ')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/[`*_]/g, '')
    .trim();
  if (!plain) return 'Dubu technical documentation.';
  return plain.length > 170 ? `${plain.slice(0, 167)}...` : plain;
}

export function stripLeadingH1(body: string): string {
  return body.replace(/^\s*#\s+.+?\r?\n+/, '');
}

export function resolveAllDocs(entries: DocEntry[]): {
  docs: ResolvedDoc[];
  bySlug: Map<string, ResolvedDoc>;
  sections: Array<{ title: string; items: Array<{ doc: ResolvedDoc; label: string; summary: string }> }>;
} {
  const rawMap = new Map<string, DocEntry>();
  for (const entry of entries) {
    rawMap.set(normalizeDocSlug(entry.id), entry);
  }

  const sectionForSlug = new Map<string, string>();
  const labelForSlug = new Map<string, string>();
  const summaryForSlug = new Map<string, string>();

  for (const section of DOCS_NAV) {
    for (const item of section.items) {
      sectionForSlug.set(item.slug, section.title);
      labelForSlug.set(item.slug, item.label);
      if (item.summary) summaryForSlug.set(item.slug, item.summary);
    }
  }

  const bySlug = new Map<string, ResolvedDoc>();
  const docs: ResolvedDoc[] = [];

  for (const [slug, entry] of rawMap.entries()) {
    const body = entry.body ?? '';
    const title = entry.data.title ?? extractTitle(body, slug);
    const description = entry.data.description ?? summaryForSlug.get(slug) ?? extractDescription(body);
    const relInDocs = (entry.id.endsWith('.md') ? entry.id : `${entry.id}.md`).replaceAll('\\', '/');
    const resolved: ResolvedDoc = {
      entry,
      slug,
      title,
      description,
      section: sectionForSlug.get(slug) ?? 'Reference',
      bodyWithoutH1: stripLeadingH1(body),
      relInDocs,
      sourceRelPath: `docs/${relInDocs}`,
    };
    bySlug.set(slug, resolved);
    docs.push(resolved);
  }

  const used = new Set<string>();
  const sections: Array<{
    title: string;
    items: Array<{ doc: ResolvedDoc; label: string; summary: string }>;
  }> = [];

  for (const navSection of DOCS_NAV satisfies DocNavSection[]) {
    const items: Array<{ doc: ResolvedDoc; label: string; summary: string }> = [];
    for (const navItem of navSection.items) {
      const doc = bySlug.get(navItem.slug);
      if (doc) {
        used.add(navItem.slug);
        items.push({
          doc,
          label: navItem.label,
          summary: navItem.summary ?? doc.description,
        });
      }
    }
    if (items.length > 0) {
      sections.push({ title: navSection.title, items });
    }
  }

  const extras = docs
    .filter((d) => !used.has(d.slug))
    .sort((a, b) => a.slug.localeCompare(b.slug));
  if (extras.length > 0) {
    sections.push({
      title: 'Additional Docs',
      items: extras.map((doc) => ({
        doc,
        label: doc.title,
        summary: doc.description,
      })),
    });
  }

  return { docs, bySlug, sections };
}
