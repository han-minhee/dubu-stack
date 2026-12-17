import { defineConfig } from 'astro/config';
import sitemap from '@astrojs/sitemap';
import { remarkDocLinks } from './src/lib/remark-doc-links.mjs';

const siteUrl = process.env.SITE_URL || 'https://han-minhee.github.io';
const basePath = process.env.SITE_BASE ?? '/dubu-stack';

export default defineConfig({
  site: siteUrl,
  base: basePath,
  trailingSlash: 'always',
  integrations: [sitemap()],
  markdown: {
    shikiConfig: {
      themes: {
        light: 'github-light',
        dark: 'github-dark',
      },
      defaultColor: false,
    },
    remarkPlugins: [[remarkDocLinks, { base: basePath }]],
  },
});
