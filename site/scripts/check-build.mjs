import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const SITE_ROOT = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
const DIST_DIR = path.join(SITE_ROOT, 'dist');
const SOURCE_ICON = path.resolve(SITE_ROOT, '..', 'docs', 'assets', 'dubu-icon.svg');
const DIST_ICON = path.join(DIST_DIR, 'dubu-icon.svg');

const rawBase = process.env.SITE_BASE ?? '/dubu-stack';
const basePrefix =
  rawBase === '/' || rawBase === '' ? '' : `/${rawBase.replace(/^\/+|\/+$/g, '')}`;

const requiredFiles = [
  'index.html',
  '404.html',
  'dubu-icon.svg',
  'search-index.json',
  'docs/index.html',
  'docs/setup/index.html',
  'docs/why-dubu/index.html',
  'docs/serving/index.html',
  'docs/quantization/index.html',
  'docs/formats/index.html',
  'docs/deployment/index.html',
  'docs/usb4/index.html',
  'docs/media/pipeline/index.html',
  'docs/media/magi2/index.html',
  'docs/systems/index.html',
  'docs/architecture/index.html',
  'docs/engine/configuration/index.html',
  'docs/engine/device-matrix/index.html',
  'docs/engine/npu/index.html',
  'docs/engine/android/index.html',
];

for (const rel of requiredFiles) {
  const full = path.join(DIST_DIR, rel);
  if (!fs.existsSync(full)) {
    throw new Error(`Missing required build output: ${full}`);
  }
}

const srcIconText = fs.readFileSync(SOURCE_ICON, 'utf8').replace(/\r\n/g, '\n').trim();
const distIconText = fs.readFileSync(DIST_ICON, 'utf8').replace(/\r\n/g, '\n').trim();
if (srcIconText !== distIconText) {
  throw new Error('site/dist/dubu-icon.svg does not match docs/assets/dubu-icon.svg');
}

function collectHtmlFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...collectHtmlFiles(full));
    } else if (entry.isFile() && entry.name.endsWith('.html')) {
      out.push(full);
    }
  }
  return out;
}

function resolveDistTarget(urlPath) {
  let clean = urlPath;
  if (basePrefix && clean.startsWith(basePrefix)) {
    clean = clean.slice(basePrefix.length) || '/';
  } else if (basePrefix && clean.startsWith('/')) {
    return null;
  }
  clean = clean.replace(/^\/+/, '');
  if (!clean) return path.join(DIST_DIR, 'index.html');

  const direct = path.join(DIST_DIR, clean);
  if (fs.existsSync(direct) && fs.statSync(direct).isFile()) return direct;
  const asIndex = path.join(DIST_DIR, clean, 'index.html');
  if (fs.existsSync(asIndex) && fs.statSync(asIndex).isFile()) return asIndex;
  return null;
}

const htmlFiles = collectHtmlFiles(DIST_DIR);
const errors = [];

for (const file of htmlFiles) {
  const relFile = path.relative(DIST_DIR, file);
  const html = fs.readFileSync(file, 'utf8');

  if (!/<title>[^<]+<\/title>/i.test(html)) {
    errors.push(`${relFile}: missing <title>`);
  }
  if (!/<h1[\s>]/i.test(html)) {
    errors.push(`${relFile}: missing <h1>`);
  }
  if (!/<meta\s+name="description"\s+content="[^"]+"/i.test(html)) {
    errors.push(`${relFile}: missing meta description`);
  }

  const linkMatches = html.matchAll(/(?:href|src)="([^"]+)"/g);
  for (const match of linkMatches) {
    const raw = match[1];
    if (
      !raw ||
      raw.startsWith('#') ||
      raw.startsWith('http://') ||
      raw.startsWith('https://') ||
      raw.startsWith('mailto:') ||
      raw.startsWith('data:')
    ) {
      continue;
    }

    const noHash = raw.split('#')[0].split('?')[0];
    if (!noHash) continue;

    if (noHash.endsWith('.md')) {
      errors.push(`${relFile}: unrewritten markdown link '${raw}'`);
      continue;
    }

    if (noHash.startsWith('/')) {
      const target = resolveDistTarget(noHash);
      if (!target) {
        errors.push(`${relFile}: broken internal link '${raw}' (base='${basePrefix}')`);
      }
    }
  }
}

if (errors.length > 0) {
  throw new Error(`Build verification failed:\n${errors.join('\n')}`);
}

console.log(`Verified ${htmlFiles.length} HTML pages in ${DIST_DIR} (base='${basePrefix || '/'}')`);
