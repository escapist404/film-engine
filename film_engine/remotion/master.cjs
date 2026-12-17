// Renders any range of frames at arbitrary resolution and fps from spec/pipeline.json.
const fs = require('node:fs');
const {createRequire} = require('node:module');
const path = require('node:path');

function findConfig(startDir) {
  const envCfg = process.env.FILM_CONFIG || process.env.TEASER_CONFIG;
  if (envCfg) return path.resolve(envCfg);
  let cur = path.resolve(startDir);
  for (let i = 0; i < 6; i++) {
    for (const rel of ['spec/pipeline.json', 'pipeline.json']) {
      const cand = path.join(cur, rel);
      if (fs.existsSync(cand)) return cand;
    }
    const parent = path.dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  throw Error('Could not locate spec/pipeline.json; pass --config or set FILM_CONFIG');
}

function parseCli(argv) {
  const opts = {
    config: null,
    animDir: null,
    width: null,
    height: null,
    fps: null,
    plateMode: 'png',
    plateDir: null,
    outDir: null,
    concurrency: 8,
    ranges: [],
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--config') opts.config = path.resolve(process.cwd(), argv[++i]);
    else if (a === '--anim-dir') opts.animDir = path.resolve(process.cwd(), argv[++i]);
    else if (a === '--width') opts.width = Number(argv[++i]);
    else if (a === '--height') opts.height = Number(argv[++i]);
    else if (a === '--fps') opts.fps = Number(argv[++i]);
    else if (a === '--plate-mode') opts.plateMode = argv[++i];
    else if (a === '--plate-dir') opts.plateDir = argv[++i];
    else if (a === '--out-dir') opts.outDir = argv[++i];
    else if (a === '--concurrency') opts.concurrency = Number(argv[++i]);
    else if (a.startsWith('--')) throw Error(`Unknown flag: ${a}`);
    else opts.ranges.push(a);
  }
  return opts;
}

async function run() {
  const opts = parseCli(process.argv.slice(2));
  if (!opts.config) opts.config = findConfig(opts.animDir || process.cwd());
  const pipeline = JSON.parse(fs.readFileSync(opts.config, 'utf8'));
  const projRoot = path.resolve(path.dirname(opts.config), (pipeline.project && pipeline.project.root) || '.');
  const resolveProj = (p) => path.resolve(projRoot, p);
  const animDir = opts.animDir || resolveProj(pipeline.paths.anim_dir);
  const animRequire = createRequire(path.join(animDir, 'package.json'));
  const {bundle} = animRequire('@remotion/bundler');
  const {selectComposition, renderFrames, RenderInternals} = animRequire('@remotion/renderer');
  const script = JSON.parse(fs.readFileSync(resolveProj(pipeline.paths.narration), 'utf8'));

  const canvas = pipeline.project.canvas;
  const defaults = pipeline.project.defaults || {};
  if (opts.width === null && opts.height === null) {
    opts.width = defaults.width || canvas.width;
    opts.height = defaults.height || canvas.height;
  } else if (opts.width === null) {
    opts.width = Math.max(2, Math.round((opts.height * canvas.width) / canvas.height / 2) * 2);
  } else if (opts.height === null) {
    opts.height = Math.max(2, Math.round((opts.width * canvas.height) / canvas.width / 2) * 2);
  }
  if (opts.fps === null) opts.fps = defaults.fps || script.fps;

  const tag = `${opts.width}x${opts.height}p${opts.fps}`;
  const publicDir = resolveProj(pipeline.paths.public_dir);
  const defaultPlateAbs = opts.plateMode === 'mp4'
    ? resolveProj(pipeline.paths.plates_dir)
    : path.join(resolveProj(pipeline.paths.renders_dir), tag);
  const plateDir = opts.plateDir || path.relative(publicDir, defaultPlateAbs).split(path.sep).join('/');
  const outDir = opts.outDir
    ? path.resolve(process.cwd(), opts.outDir)
    : path.join(resolveProj(pipeline.paths.work_dir), tag, 'frames');

  const total = Math.round(script.total_frames * opts.fps / script.fps);
  const key = n => String(n).padStart(5, '0') + '.png';
  const file = n => path.join(outDir, key(n));
  const browserExecutable = process.env.CHROME || null;

  fs.mkdirSync(outDir, {recursive: true});
  const inputs = {
    '../../../spec/pipeline.json$': opts.config,
    '../../../spec/narration.json$': resolveProj(pipeline.paths.narration),
    '../../../../spec/narration.json$': resolveProj(pipeline.paths.narration),
    './cueTimeline.json$': resolveProj(pipeline.paths.timeline),
    ...(pipeline.paths.cameras ? {
      '../../../spec/cameras.json$': resolveProj(pipeline.paths.cameras),
      '../../../../spec/cameras.json$': resolveProj(pipeline.paths.cameras),
    } : {}),
    ...(pipeline.paths.projection ? {'../../../../spec/projection.json$': resolveProj(pipeline.paths.projection)} : {}),
  };
  const serveUrl = await bundle({
    entryPoint: path.resolve(animDir, 'src/index.ts'), symlinkPublicDir: true, publicDir,
    webpackOverride: (config) => ({
      ...config,
      resolve: {
        ...config.resolve,
        symlinks: false,
        modules: [path.join(animDir, 'node_modules'), ...((config.resolve && config.resolve.modules) || ['node_modules'])],
        alias: {...config.resolve.alias, ...inputs},
      },
    }),
  });
  const traceCaptions = Boolean(pipeline.paths.edit);
  const inputProps = {fps: opts.fps, plateMode: opts.plateMode, plateDir, traceCaptions};
  const options = {serveUrl, browserExecutable, inputProps, chromiumOptions: {gl: 'angle'}};
  const composition = await selectComposition({...options, id: pipeline.project.composition});
  if (composition.fps !== opts.fps || composition.durationInFrames !== total) {
    throw Error(`Unexpected timing: got ${composition.durationInFrames}@${composition.fps}fps, expected ${total}@${opts.fps}fps`);
  }
  const scale = Math.max(opts.width / composition.width, opts.height / composition.height);
  const expectedW = Math.round(composition.width * scale);
  const expectedH = Math.round(composition.height * scale);

  const frames = [];
  for (const part of opts.ranges) {
    const [start, last = start] = part.split(':').map(Number);
    if (!(0 <= start && start <= last && last < total)) throw Error(`Invalid range ${part} for total ${total}`);
    for (let n = start; n <= last; n++) if (!fs.existsSync(file(n))) frames.push(n);
  }
  if (!frames.length) return;
  const trace = new Map();

  await renderFrames({
    ...options,
    composition,
    frames,
    outputDir: null,
    scale,
    imageFormat: 'png',
    concurrency: Math.min(opts.concurrency, RenderInternals.resolveConcurrency('100%')),
    timeoutInMilliseconds: 120000,
    muted: true,
    onBrowserLog: ({text}) => {
      if (!text.startsWith('CAPTION_TRACE ')) return;
      const sample = JSON.parse(text.slice('CAPTION_TRACE '.length));
      trace.set(sample.frame, sample);
    },
    onStart: () => {},
    onFrameUpdate: n => { if (n % 60 === 0) console.log(n, frames.length); },
    onFrameBuffer: (buf, n) => {
      const w = buf.readUInt32BE(16);
      const h = buf.readUInt32BE(20);
      if (w !== expectedW || h !== expectedH) {
        throw Error(`Unexpected dimensions ${w}x${h}, expected ${expectedW}x${expectedH}`);
      }
      fs.writeFileSync(file(n) + '.tmp', buf);
      fs.renameSync(file(n) + '.tmp', file(n));
    },
  });
  if (frames.some(n => !fs.existsSync(file(n)))) throw Error('Missing frames');
  if (traceCaptions) {
    const folder = path.join(outDir, '.captions');
    fs.mkdirSync(folder, {recursive: true});
    const records = frames.filter((n) => trace.has(n)).map((n) => trace.get(n));
    const name = path.join(folder, frames[0] + '-' + frames[frames.length-1] + '.json');
    fs.writeFileSync(name + '.tmp', JSON.stringify(records) + '\n');
    fs.renameSync(name + '.tmp', name);
  }
}

run().catch(e => { console.error(e); process.exitCode = 1; });
