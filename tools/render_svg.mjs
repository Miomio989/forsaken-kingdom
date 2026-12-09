import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

// Allow resolving @resvg/resvg-js from either local node_modules or NODE_PATH
const require = createRequire(import.meta.url);
let Resvg;
try {
  ({ Resvg } = require('@resvg/resvg-js'));
} catch {
  ({ Resvg } = require(path.resolve('/app/node_modules/@resvg/resvg-js')));
}

const manifestPath = process.argv[2];
if (!manifestPath) {
  console.error('Usage: node render_svg.mjs <manifest.json>');
  process.exit(1);
}

const jobs = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
for (const job of jobs) {
  const svgData = fs.readFileSync(job.svg, 'utf-8');
  const opts = {
    fitTo: { mode: 'width', value: job.width || 1024 },
    shapeRendering: 2, // geometricPrecision
    imageRendering: 0, // optimizeQuality
  };
  if (job.background) {
    opts.background = job.background;
  }
  const resvg = new Resvg(svgData, opts);
  const rendered = resvg.render();
  const pngBuffer = rendered.asPng();
  fs.mkdirSync(path.dirname(job.png), { recursive: true });
  fs.writeFileSync(job.png, pngBuffer);
}
console.log(`Rasterized ${jobs.length} SVG assets cleanly.`);
