import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import { resolveAllDocs } from '../lib/docs';
import { withBase } from '../lib/paths';

export const GET: APIRoute = async () => {
  const entries = await getCollection('docs');
  const { docs } = resolveAllDocs(entries);

  const items = docs.map((doc) => {
    const body = doc.entry.body ?? '';
    const headings = Array.from(body.matchAll(/^#{2,3}\s+(.+)$/gm))
      .map((m) => m[1].replace(/`/g, '').trim())
      .join(' · ');
    return {
      title: doc.title,
      slug: doc.slug,
      url: withBase(`/docs/${doc.slug}/`),
      section: doc.section,
      description: doc.description,
      headings,
    };
  });

  return new Response(JSON.stringify(items), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
};
