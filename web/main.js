import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

// ───────────────────────────────────────────────────────────── setup
const Q = new URLSearchParams(location.search);
const VIDEO = Q.has('video');
const VW = +Q.get('w') || 1080, VH = +Q.get('h') || 1350;
if (VIDEO) document.body.classList.add('video');

function decodeCloud(c) {  // int16-quantised xyz (base64) -> Float32Array in mm
  const bin = atob(c.xyz), q = new Int16Array(new Uint8Array([...bin].map(ch => ch.charCodeAt(0))).buffer);
  const out = new Float32Array(q.length);
  for (let i = 0; i < q.length; i++) { const k = i % 3; out[i] = c.lo[k] + (q[i] + 32768) / 65535 * (c.hi[k] - c.lo[k]); }
  return out.buffer;
}
const [D, headBuf, cortexBuf] = await Promise.all([
  fetch('data/data.json').then(r => r.json()),
  fetch('data/head.json').then(r => r.json()).then(decodeCloud),
  fetch('data/cortex.json').then(r => r.json()).then(decodeCloud),
]);

const C = D.electrodes.length;
const COL = {
  all: new THREE.Color('#ff8a3d'), hear: new THREE.Color('#ff7a1f'), see: new THREE.Color('#3cc8ff'),
  hear_left: new THREE.Color('#ff7a1f'), hear_right: new THREE.Color('#ff9a3a'),
  see_left: new THREE.Color('#3cc8ff'), see_right: new THREE.Color('#5aa8ff'),
};
const GROUP = { all: [0, 1, 2, 3], hear: [0, 1], see: [2, 3], hear_left: [0], hear_right: [1], see_left: [2], see_right: [3] };
const CLS = D.meta.classes;

// head frame (mm; x right, y front, z up) -> scene (x right, y up, nose toward -z), centred on scalp sphere
const SC = D.sphere.center, S = 1 / 100;
const toScene = (x, y, z) => new THREE.Vector3((x - SC[0]) * S, (z - SC[2]) * S, -(y - SC[1]) * S);
function cloudFrom(buf) {
  const a = new Float32Array(buf), out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i += 3) {
    out[i] = (a[i] - SC[0]) * S; out[i + 1] = (a[i + 2] - SC[2]) * S; out[i + 2] = -(a[i + 1] - SC[1]) * S;
  }
  return out;
}
const EP = D.electrodes.map(e => toScene(...e.pos));

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: VIDEO, powerPreference: 'high-performance' });
const W = () => VIDEO ? VW : innerWidth, H = () => VIDEO ? VH : innerHeight;
renderer.setPixelRatio(VIDEO ? 1 : Math.min(devicePixelRatio, 2));
renderer.setSize(W(), H());
renderer.setClearColor(0x000000, 1);
document.getElementById('stage').appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(VIDEO ? 34 : 32, W() / H(), 0.05, 100);
camera.position.set(-3.2, 1.4, -4.6);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.dampingFactor = 0.06;
controls.autoRotate = !VIDEO; controls.autoRotateSpeed = 0.45;
controls.minDistance = 2.4; controls.maxDistance = 12; controls.enablePan = false;
const LOOK = new THREE.Vector3(0, -0.28, 0);
controls.target.copy(LOOK);

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(W(), H()), 1.05, 0.55, 0.12);
composer.addPass(bloom);
composer.addPass(new OutputPass());

const shared = {
  uTime: { value: 0 }, uPR: { value: renderer.getPixelRatio() * H() / 1000 },
  uCam: { value: camera.position },
};

// ───────────────────────────────────────────────────────────── point clouds (scalp + cortex)
const elecUniform = Array.from({ length: C }, () => new THREE.Vector4());
const cloudVert = `
  #define NE ${C}
  uniform float uTime, uPR, uSize, uReveal, uOpacity, uBack, uFall, uGlowAmt, uFloor;
  uniform vec3 uBase, uGlow;
  uniform vec4 uE[NE];
  attribute float aRnd;
  varying vec3 vCol; varying float vA;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vec4 mv = viewMatrix * wp;
    gl_Position = projectionMatrix * mv;
    vec3 n = normalize(position);
    vec3 v = normalize(cameraPosition - wp.xyz);
    float facing = smoothstep(-0.35, 0.55, dot(n, v));
    float g = 0.0;
    for (int i = 0; i < NE; i++) { vec3 d = position - uE[i].xyz; g += uE[i].w * exp(-dot(d, d) * uFall); }
    g = min(g, 1.6);
    float rv = smoothstep(uReveal - 0.04, uReveal, position.y);
    float band = exp(-pow((position.y - uReveal) * 26.0, 2.0)) * step(-1.5, uReveal);
    float tw = 0.85 + 0.15 * sin(uTime * 1.7 + aRnd * 40.0);
    vCol = uBase * (0.45 + 0.55 * aRnd) * tw + uGlow * g * uGlowAmt + vec3(0.75, 0.85, 1.0) * band * 1.3;
    float neck = smoothstep(uFloor - 0.45, uFloor + 0.35, position.y);
    vA = ((mix(uBack, 1.0, facing) * rv * uOpacity) + band * 0.8) * neck;
    gl_PointSize = uSize * uPR * (0.55 + 0.9 * aRnd) * (1.0 + 0.6 * g * uGlowAmt) / -mv.z;
  }`;
const cloudFrag = `
  varying vec3 vCol; varying float vA;
  void main() {
    float d = length(gl_PointCoord - 0.5);
    float a = smoothstep(0.5, 0.05, d);
    gl_FragColor = vec4(vCol, a * vA);
  }`;
function makeCloud(pos, o) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const r = new Float32Array(pos.length / 3);
  let s = 1234567; for (let i = 0; i < r.length; i++) { s = (s * 16807) % 2147483647; r[i] = s / 2147483647; }
  g.setAttribute('aRnd', new THREE.BufferAttribute(r, 1));
  const m = new THREE.ShaderMaterial({
    vertexShader: cloudVert, fragmentShader: cloudFrag, transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: shared.uTime, uPR: shared.uPR, uSize: { value: o.size }, uReveal: { value: -9 },
      uOpacity: { value: o.opacity }, uBack: { value: o.back }, uFall: { value: o.fall },
      uGlowAmt: { value: 0 }, uFloor: { value: o.floor ?? -9 }, uBase: { value: new THREE.Color(o.base) }, uGlow: { value: new THREE.Color('#ff7a1f') },
      uE: { value: elecUniform },
    },
  });
  const p = new THREE.Points(g, m); p.frustumCulled = false; scene.add(p); return p;
}
const head = makeCloud(cloudFrom(headBuf), { size: 9.5, opacity: 0.55, back: 0.07, fall: 55, base: '#dfe6f2', floor: -0.95 });
const cortex = makeCloud(cloudFrom(cortexBuf), { size: 8, opacity: 0.24, back: 0.4, fall: 16, base: '#8a8fe0' });

// ───────────────────────────────────────────────────────────── electrodes
const eGeo = new THREE.BufferGeometry();
eGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(EP.flatMap(p => [p.x, p.y, p.z])), 3));
const eAct = new Float32Array(C), eAlive = new Float32Array(C).fill(1), eFlash = new Float32Array(C), eSel = new Float32Array(C), eShow = new Float32Array(C);
for (const [k, a] of Object.entries({ aAct: eAct, aAlive: eAlive, aFlash: eFlash, aSel: eSel, aShow: eShow }))
  eGeo.setAttribute(k, new THREE.BufferAttribute(a, 1));
const eMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  uniforms: { uPR: shared.uPR, uTime: shared.uTime, uColor: { value: COL.all.clone() } },
  vertexShader: `
    uniform float uPR, uTime; uniform vec3 uColor;
    attribute float aAct, aAlive, aFlash, aSel, aShow;
    varying vec3 vCol; varying float vA, vCore;
    void main() {
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vec4 mv = viewMatrix * wp;
      gl_Position = projectionMatrix * mv;
      float facing = smoothstep(-0.25, 0.45, dot(normalize(position), normalize(cameraPosition - wp.xyz)));
      float act = aAct * aAlive;
      vec3 alive = mix(uColor * 0.9, vec3(1.0, 0.92, 0.82), 0.25 + 0.5 * act);
      vec3 dead = vec3(0.22, 0.24, 0.3);
      vCol = mix(dead, alive, aAlive) + vec3(1.0, 0.35, 0.2) * aFlash * 2.0 + vec3(1.0) * aSel * 0.6;
      vA = mix(0.18, 1.0, facing) * aShow;
      vCore = aAlive;
      float s = mix(16.0, 44.0 + 60.0 * act, aAlive) + aFlash * 90.0 + aSel * (30.0 + 8.0 * sin(uTime * 4.0));
      gl_PointSize = s * uPR * aShow / -mv.z;
    }`,
  fragmentShader: `
    varying vec3 vCol; varying float vA, vCore;
    void main() {
      float d = length(gl_PointCoord - 0.5) * 2.0;
      float core = smoothstep(0.32, 0.0, d) * (0.6 + 0.8 * vCore);
      float halo = exp(-d * d * 5.5) * 0.75;
      float a = (core + halo) * vA;
      gl_FragColor = vec4(mix(vCol, vec3(1.0), core * 0.55), a);
    }`,
});
const electrodes = new THREE.Points(eGeo, eMat); electrodes.frustumCulled = false; scene.add(electrodes);

// headband rings
const rings = [];
for (let k = 0; k < 4; k++) {
  const m = new THREE.Mesh(new THREE.RingGeometry(0.05, 0.057, 64),
    new THREE.MeshBasicMaterial({ color: '#ffb066', transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
  const m2 = m.clone(); m2.material = m.material.clone();
  scene.add(m, m2); rings.push([m, m2]);
}
function placeRings(ids) {
  ids.forEach((e, k) => {
    for (const r of rings[k]) {
      const p = EP[e].clone(), n = p.clone().normalize();
      r.position.copy(p.add(n.clone().multiplyScalar(0.012)));
      r.lookAt(r.position.clone().add(n));
    }
  });
}
placeRings(D.headband.electrodes);

// ───────────────────────────────────────────────────────────── arcs that hug the scalp
const arcVert = `
  varying float vU; varying float vF;
  void main() {
    vU = uv.x;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vF = smoothstep(-0.3, 0.45, dot(normalize(position), normalize(cameraPosition - wp.xyz)));
    gl_Position = projectionMatrix * viewMatrix * wp;
  }`;
const arcFrag = `
  uniform float uTime, uW, uAlpha, uPhase, uSpeed, uPulse, uGrow;
  uniform vec3 uColor;
  varying float vU; varying float vF;
  void main() {
    if (vU > uGrow) discard;
    float s = fract(uTime * uSpeed + uPhase);
    float x = vU - s;
    float g = exp(-x * x * 260.0) + exp(-(x + 1.0) * (x + 1.0) * 260.0) + exp(-(x - 1.0) * (x - 1.0) * 260.0);
    float tail = exp(-max(x, 0.0) * 9.0) * step(0.0, x) * 0.0 + exp(-max(-x, 0.0) * 10.0) * step(x, 0.0) * 0.35 * step(-0.6, x);
    float pulse = (g + tail) * uPulse;
    float ends = smoothstep(0.0, 0.06, vU) * smoothstep(1.0, 0.94, vU);
    vec3 col = uColor * (0.25 + 0.9 * uW) + vec3(1.0, 0.86, 0.66) * pulse * (0.4 + 1.6 * uW);
    float a = (0.12 + 0.88 * uW) * uAlpha * mix(0.1, 1.0, vF) * (0.35 + 0.65 * ends);
    gl_FragColor = vec4(col, a);
  }`;
const arcs = new Map(); // key "i-j" -> arc
const keyOf = (i, j) => i < j ? `${i}-${j}` : `${j}-${i}`;
function arcCurve(i, j) {
  const a = EP[i], b = EP[j], ra = a.length(), rb = b.length();
  const chord = a.distanceTo(b), pts = [];
  const ua = a.clone().normalize(), ub = b.clone().normalize();
  const ang = ua.angleTo(ub);
  for (let k = 0; k <= 40; k++) {
    const t = k / 40;
    const d = ang < 1e-4 ? ua.clone() : ua.clone().multiplyScalar(Math.sin((1 - t) * ang) / Math.sin(ang))
      .add(ub.clone().multiplyScalar(Math.sin(t * ang) / Math.sin(ang)));
    const r = ra + (rb - ra) * t + (0.012 + 0.16 * chord) * Math.sin(Math.PI * t);
    pts.push(d.normalize().multiplyScalar(r));
  }
  return new THREE.CatmullRomCurve3(pts);
}
let seedPhase = 7;
const rnd = () => (seedPhase = (seedPhase * 16807) % 2147483647) / 2147483647;
function getArc(i, j) {
  const k = keyOf(i, j);
  if (arcs.has(k)) return arcs.get(k);
  const [a, b] = i < j ? [i, j] : [j, i];
  const geo = new THREE.TubeGeometry(arcCurve(a, b), 64, 0.0068, 6, false);
  const u = {
    uTime: shared.uTime, uW: { value: 0 }, uAlpha: { value: 0 }, uPhase: { value: rnd() },
    uSpeed: { value: (0.35 + 0.35 * rnd()) * (rnd() < 0.5 ? 1 : -1) }, uPulse: { value: 0 },
    uGrow: { value: 1 }, uColor: { value: COL.all.clone() },
  };
  const mat = new THREE.ShaderMaterial({ vertexShader: arcVert, fragmentShader: arcFrag, uniforms: u,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
  const mesh = new THREE.Mesh(geo, mat); mesh.frustumCulled = false; scene.add(mesh);
  const arc = { a, b, mesh, u, alpha: 0, w: 0, target: 0, wTarget: 0, color: COL.all.clone(), grow: 1 };
  arcs.set(k, arc); return arc;
}
const FULL = D.edges.map(([i, j]) => [i, j]);
const edgeIndex = new Map(FULL.map(([i, j], k) => [keyOf(i, j), k]));
FULL.forEach(([i, j]) => getArc(i, j));

// same rewiring rule as the Python graph: undirected k-NN among the electrodes still on
function knn(keep, k = D.meta.k_neighbors) {
  const out = new Set();
  if (keep.length < 2) return [];
  for (const i of keep) {
    const ds = keep.filter(j => j !== i).map(j => [EP[i].distanceToSquared(EP[j]), j]).sort((x, y) => x[0] - y[0]);
    for (const [, j] of ds.slice(0, Math.min(k, keep.length - 1))) out.add(keyOf(i, j));
  }
  return [...out].map(s => s.split('-').map(Number));
}

// ───────────────────────────────────────────────────────────── derived weights
const norm = a => { const lo = Math.min(...a), hi = Math.max(...a); return a.map(v => (v - lo) / (hi - lo + 1e-9)); };
const meanRows = rows => rows[0].map((_, k) => rows.reduce((s, r) => s + r[k], 0) / rows.length);
const attAll = meanRows(D.attention);
const attW = {}; const nodeW = {};
for (const g of Object.keys(GROUP)) {
  const rel = meanRows(GROUP[g].map(c => D.attention[c])).map((v, k) => g === 'all' ? v : v / attAll[k]);
  attW[g] = norm(rel).map(v => Math.pow(v, 1.6));
  nodeW[g] = g === 'all' ? norm(meanRows(D.saliency)) : D.constellations[g].nodes;
}
const constSet = {};
for (const g of Object.keys(GROUP)) if (g !== 'all') {
  const c = D.constellations[g], sc = norm(c.edge_score);
  constSet[g] = new Map(c.edges.map((e, r) => [e, 0.55 + 0.45 * sc[r]]));
}
const salAll = norm(meanRows(D.saliency));

// dropout orders: greedy consensus, and a fixed random order
const ORDER = { greedy: D.dropout.order.slice() };
{ const r = [...Array(C).keys()]; let s = 99; for (let i = C - 1; i > 0; i--) { s = (s * 16807) % 2147483647; const j = s % (i + 1); [r[i], r[j]] = [r[j], r[i]]; } ORDER.random = r; }
const keptAt = (strategy, n) => ORDER[strategy].slice(C - n);
function interp(xs, ys, x) {  // xs descending electrode counts
  for (let k = 0; k < xs.length - 1; k++) if (x <= xs[k] && x >= xs[k + 1]) {
    const t = (xs[k] - x) / (xs[k] - xs[k + 1]); return ys[k] + (ys[k + 1] - ys[k]) * t;
  }
  return x >= xs[0] ? ys[0] : ys[ys.length - 1];
}
const accAt = (s, n) => interp(D.dropout.counts, s === 'greedy' ? D.dropout.greedy_mean : D.dropout.random_mean, n);
const hvAt = (s, n) => interp(D.dropout.counts, s === 'greedy' ? D.dropout.greedy_hv : D.dropout.random_hv, n);

// ERP-driven activity
const ERP = D.erp, NT = ERP.t.length;
function erpAt(group, tSec) { // tSec in [-0.2, 0.8]
  const f = Math.max(0, Math.min(NT - 1.001, (tSec - ERP.t[0]) / (ERP.t[1] - ERP.t[0])));
  const k = Math.floor(f), w = f - k, cs = GROUP[group];
  const act = new Float32Array(C); let gfp = 0;
  for (let e = 0; e < C; e++) {
    let v = 0; for (const c of cs) v += (ERP.amp[c][e][k] * (1 - w) + ERP.amp[c][e][k + 1] * w) / cs.length;
    act[e] = Math.abs(v); gfp += v * v;
  }
  return { act, gfp: Math.sqrt(gfp / C) };
}
let erpMax = 0; for (const g of ['hear', 'see', ...CLS]) for (let t = -0.2; t < 0.8; t += 0.02) erpMax = Math.max(erpMax, erpAt(g, t).gfp);

// ───────────────────────────────────────────────────────────── UI wiring
const $ = id => document.getElementById(id);
const pct = v => `${Math.round(v * 100)}`;
$('accBig').innerHTML = `${(D.meta.gat_acc * 100).toFixed(1)}<small>%</small>`;
$('accBar').style.width = `${D.meta.gat_acc * 100}%`;
$('linAcc').textContent = `${(D.meta.linear_probe_acc * 100).toFixed(1)}%`;
$('nInfo').textContent = `${D.meta.n_trials} · ${C}`;
$('bandAcc').textContent = `${(D.headband.acc * 100).toFixed(1)}%`;

const state = {
  mode: 'explore', group: 'all', strategy: 'greedy', n: C, dropT: 0, scrub: false, stimT: 0,
  tour: false, tourT: 0, hover: -1,
};
function setMode(m) {
  if (m === 'tour') { startTour(); return; }
  stopTour();
  state.mode = m;
  document.querySelectorAll('#modes button').forEach(b => b.classList.toggle('on', b.dataset.mode === m));
  $('dropCard').style.display = m === 'dropout' ? '' : 'none';
  $('statsCard').style.display = m === 'dropout' ? 'none' : '';
  $('stim').style.display = m === 'stimulus' ? 'flex' : 'none';
  $('chips').style.display = m === 'dropout' ? 'none' : '';
  if (m === 'stimulus' && state.group === 'all') setGroup('hear_left');
  if (m === 'dropout') { state.dropT = 0; state.scrub = false; }
  if (m === 'stimulus') state.stimT = 0;
}
function setGroup(g) {
  state.group = g;
  document.querySelectorAll('#chips button').forEach(b => b.classList.toggle('on', b.dataset.c === g));
  setStimIcon(g);
}
document.querySelectorAll('#modes button').forEach(b => b.onclick = () => setMode(b.dataset.mode));
document.querySelectorAll('#chips button').forEach(b => b.onclick = () => setGroup(b.dataset.c));
document.querySelectorAll('#strategy button').forEach(b => b.onclick = () => {
  state.strategy = b.dataset.s; state.dropT = 0; state.scrub = false;
  document.querySelectorAll('#strategy button').forEach(x => x.classList.toggle('on', x === b));
});
$('replay').onclick = () => { state.dropT = 0; state.scrub = false; };
$('slider').oninput = e => { state.scrub = true; state.n = +e.target.value; };
$('slider').max = C;

const SPEAKER = `<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#ff7a1f" stroke-width="1.6" stroke-linecap="round"><path d="M4 9h3l5-4v14l-5-4H4z" fill="rgba(255,122,31,.15)"/><path d="M16 9a4 4 0 0 1 0 6M18.5 6.5a8 8 0 0 1 0 11"/></svg>`;
const CHECKER = (() => { let s = ''; for (let y = 0; y < 6; y++) for (let x = 0; x < 6; x++) if ((x + y) % 2) s += `<rect x="${x * 4}" y="${y * 4}" width="4" height="4" fill="#3cc8ff"/>`; return `<svg width="28" height="28" viewBox="0 0 24 24"><rect width="24" height="24" fill="rgba(60,200,255,.12)"/>${s}</svg>`; })();
const STIM_LBL = { hear: 'Tones · both ears', see: 'Checkerboards · both sides', hear_left: 'Tone · left ear', hear_right: 'Tone · right ear',
  see_left: 'Checkerboard · left visual field', see_right: 'Checkerboard · right visual field', all: 'All stimuli' };
function setStimIcon(g) {
  const isSee = g.startsWith('see');
  $('stimIcon').innerHTML = isSee ? CHECKER : SPEAKER;
  $('stimLbl').textContent = STIM_LBL[g] + ' · slowed 4×';
  $('stimLbl').style.color = isSee ? 'var(--see)' : 'var(--hear)';
  $('stimProg').style.background = isSee ? 'var(--see)' : 'var(--hear)';
  $('stimProg').style.boxShadow = `0 0 12px ${isSee ? 'var(--see)' : 'var(--hear)'}`;
}

// chart
const chart = $('chart'), cx = chart.getContext('2d');
function drawChart(n, strategy) {
  const dpr = VIDEO ? 1 : devicePixelRatio, w = chart.clientWidth, h = chart.clientHeight;
  if (chart.width !== w * dpr) { chart.width = w * dpr; chart.height = h * dpr; }
  cx.setTransform(dpr, 0, 0, dpr, 0, 0); cx.clearRect(0, 0, w, h);
  const fs = VIDEO ? 14 : 10.5, pl = VIDEO ? 40 : 30, pb = VIDEO ? 24 : 18, pt = 8, pr = 6;
  const X = c => pl + (1 - (Math.log(c) / Math.log(C))) * (w - pl - pr);   // log axis, 60 on the left
  const Y = a => pt + (1 - a) * (h - pt - pb);
  cx.font = `${fs}px Cascadia Mono, Consolas, monospace`; cx.fillStyle = '#5c6070'; cx.strokeStyle = 'rgba(255,255,255,.07)';
  for (const a of [0.25, 0.5, 0.75, 1]) { cx.beginPath(); cx.moveTo(pl, Y(a)); cx.lineTo(w - pr, Y(a)); cx.stroke(); cx.fillText(`${a * 100}`, 2, Y(a) + 4); }
  for (const c of [60, 16, 4, 1].filter(c => c <= C)) cx.fillText(`${c}`, X(c) - 6, h - 4);
  cx.setLineDash([3, 4]); cx.strokeStyle = 'rgba(255,255,255,.25)'; cx.beginPath(); cx.moveTo(pl, Y(.25)); cx.lineTo(w - pr, Y(.25)); cx.stroke(); cx.setLineDash([]);
  const cs = D.dropout.counts;
  // random band
  cx.fillStyle = 'rgba(154,160,171,.13)'; cx.beginPath();
  cs.forEach((c, k) => cx.lineTo(X(c), Y(Math.min(1, D.dropout.random_mean[k] + D.dropout.random_std[k]))));
  [...cs].reverse().forEach((c, k) => { const kk = cs.length - 1 - k; cx.lineTo(X(c), Y(Math.max(0, D.dropout.random_mean[kk] - D.dropout.random_std[kk]))); });
  cx.fill();
  const line = (ys, col, lw, upto) => {
    cx.strokeStyle = col; cx.lineWidth = lw; cx.beginPath();
    cs.forEach((c, k) => { if (c >= upto) cx.lineTo(X(c), Y(ys[k])); });
    if (upto > cs[cs.length - 1]) cx.lineTo(X(upto), Y(interp(cs, ys, upto)));
    cx.stroke(); cx.lineWidth = 1;
  };
  line(D.dropout.random_mean, 'rgba(154,160,171,.8)', VIDEO ? 2 : 1.5, strategy === 'random' ? n : 1);
  line(D.dropout.greedy_hv, 'rgba(60,200,255,.9)', VIDEO ? 2.5 : 1.6, strategy === 'greedy' ? n : 1);
  line(D.dropout.greedy_mean, '#ff8a3d', VIDEO ? 3.5 : 2.2, strategy === 'greedy' ? n : 1);
  const a = accAt(strategy, n);
  cx.fillStyle = '#fff'; cx.shadowColor = '#ff8a3d'; cx.shadowBlur = 14;
  cx.beginPath(); cx.arc(X(n), Y(a), VIDEO ? 6 : 4, 0, 7); cx.fill(); cx.shadowBlur = 0;
}
function setGauge(n, strategy) {
  const a = accAt(strategy, n), hv = hvAt(strategy, n);
  $('gArc').setAttribute('stroke-dasharray', `${235.6 * a} 314.2`);
  $('gNum').textContent = `${pct(a)}%`;
  $('nAlive').textContent = n;
  $('hvLbl').innerHTML = `hearing vs seeing <b class="num" style="color:var(--see)">${pct(hv)}%</b><br>${strategy === 'greedy' ? 'smart greedy' : 'random'} removal`;
  drawChart(n, strategy);
}

// labels
const labelsEl = $('labels'); const labelPool = [];
function showLabels(ids, extra = '') {
  while (labelPool.length < ids.length) { const d = document.createElement('div'); d.className = 'lab'; labelsEl.appendChild(d); labelPool.push(d); }
  labelPool.forEach((d, k) => {
    if (k >= ids.length) { d.style.display = 'none'; return; }
    const e = ids[k], p = EP[e].clone().project(camera);
    d.style.display = p.z < 1 ? '' : 'none';
    d.style.left = `${(p.x * .5 + .5) * W()}px`; d.style.top = `${(-p.y * .5 + .5) * H()}px`;
    d.innerHTML = `${D.electrodes[e].near}<span> ${D.electrodes[e].name}${extra}</span>`;
  });
}

// hover
const ray = new THREE.Raycaster(); ray.params.Points.threshold = 0.05; const mouse = new THREE.Vector2(-9, -9);
addEventListener('pointermove', e => { mouse.set(e.clientX / innerWidth * 2 - 1, -e.clientY / innerHeight * 2 + 1); $('tip').style.left = e.clientX + 16 + 'px'; $('tip').style.top = e.clientY + 12 + 'px'; });
function updateHover() {
  if (VIDEO) return;
  ray.setFromCamera(mouse, camera);
  const hit = ray.intersectObject(electrodes).filter(h => eAlive[h.index] > 0.5 && eShow[h.index] > 0.5)
    .sort((a, b) => a.distanceToRay - b.distanceToRay)[0];
  const tip = $('tip');
  if (!hit) { tip.style.display = 'none'; state.hover = -1; return; }
  const e = hit.index, el = D.electrodes[e]; state.hover = e;
  const nb = FULL.filter(([i, j]) => i === e || j === e).length;
  tip.style.display = 'block';
  tip.innerHTML = `<b>${el.name}</b> <span style="color:var(--mute)">≈ ${el.near}</span><br>importance <b>${pct(nodeW[state.group][e])}</b> · ${nb} links · dropped #${C - ORDER.greedy.indexOf(e)} of ${C}`;
}

// caption
function caption(eye, html, op, col) {
  $('capEye').textContent = eye; $('capEye').style.color = col || 'var(--hear)'; $('capTxt').innerHTML = html; $('caption').style.opacity = op;
}

// ───────────────────────────────────────────────────────────── frame logic
const ease = t => t < 0 ? 0 : t > 1 ? 1 : t * t * (3 - 2 * t);
const approach = (cur, tgt, dt, rate) => cur + (tgt - cur) * (1 - Math.exp(-rate * dt));
let prevKept = new Set([...Array(C).keys()]);

/** visual targets for one frame: which electrodes are on, arc weights, activity, colours */
function frameTargets(view) {
  // view: {group, n, strategy, stim (sec or null), grow, show (0..1 electrodes), pulse}
  const g = view.group, col = COL[g];
  const kept = view.n >= C ? [...Array(C).keys()] : keptAt(view.strategy, view.n);
  const keptSet = new Set(kept);
  const edges = view.n >= C ? FULL : knn(kept);
  let act = nodeW[g].map(v => 0.15 + 0.85 * v), gfp = 0;
  if (view.stim !== null && view.stim !== undefined) {
    const r = erpAt(g, view.stim); gfp = r.gfp / erpMax;
    act = Array.from(r.act, v => Math.min(1, v * 2.2));
  }
  return { g, col, kept, keptSet, edges, act, gfp };
}

function applyTargets(T, view, dt) {
  const instant = dt === 0;
  // electrodes
  for (let e = 0; e < C; e++) {
    const alive = T.keptSet.has(e) ? 1 : 0;
    if (prevKept.has(e) && !alive) eFlash[e] = 1;
    eAlive[e] = instant ? alive : approach(eAlive[e], alive, dt, 7);
    eFlash[e] = Math.max(0, eFlash[e] - dt * 1.8);
    eAct[e] = instant ? T.act[e] : approach(eAct[e], T.act[e], dt, view.stim != null ? 14 : 5);
    const showTarget = view.show ?? 1;
    eShow[e] = typeof showTarget === 'function' ? showTarget(e) : showTarget;
    eSel[e] = view.sel && view.sel.includes(e) ? 1 : 0;
  }
  prevKept = T.keptSet;
  for (const k of ['aAct', 'aAlive', 'aFlash', 'aSel', 'aShow']) eGeo.attributes[k].needsUpdate = true;
  eMat.uniforms.uColor.value.lerp(T.col, instant ? 1 : 1 - Math.exp(-dt * 5));

  // glow on scalp + cortex from electrode activity
  for (let e = 0; e < C; e++) {
    const p = EP[e]; elecUniform[e].set(p.x, p.y, p.z, eAct[e] * eAlive[e] * (view.stim != null ? 0.55 : 0.3));
  }
  for (const cl of [head, cortex]) {
    cl.material.uniforms.uGlow.value.lerp(T.col, instant ? 1 : 1 - Math.exp(-dt * 5));
    cl.material.uniforms.uGlowAmt.value = approach(cl.material.uniforms.uGlowAmt.value, view.glow ?? 0.6, instant ? 1e9 : dt, 3);
  }

  // arcs
  const live = new Map();
  const cset = constSet[T.g];
  for (const [i, j] of T.edges) {
    const k = keyOf(i, j), fi = edgeIndex.get(k);
    let w;
    if (view.n >= C && fi !== undefined) {
      if (cset) w = cset.has(fi) ? cset.get(fi) : 0.04 + 0.1 * attW[T.g][fi];
      else w = 0.08 + 0.92 * attW.all[fi];
    } else { // rerouted graph: weight from the endpoints' importance
      w = 0.15 + 0.85 * Math.sqrt(salAll[i] * salAll[j]);
      if (fi !== undefined) w = Math.max(w, 0.1 + 0.9 * attW.all[fi]);
    }
    live.set(k, w);
  }
  const pulseBase = view.pulse ?? 1;
  for (const [k, arc] of arcs) {
    const on = live.has(k);
    if (on) arc.w = instant ? live.get(k) : approach(arc.w, live.get(k), dt, 5);
    arc.alpha = instant ? +on : approach(arc.alpha, +on, dt, on ? 6 : 9);
    arc.u.uAlpha.value = arc.alpha;
    arc.u.uW.value = arc.w;
    arc.u.uGrow.value = view.grow ?? 1;
    arc.u.uColor.value.lerp(T.col, instant ? 1 : 1 - Math.exp(-dt * 5));
    const stimBoost = view.stim != null ? (0.15 + 1.6 * T.gfp) : 1;
    arc.u.uPulse.value = pulseBase * stimBoost * (arc.w > 0.3 ? 1 : 0.25);
    arc.mesh.visible = arc.alpha > 0.003;
  }
  if (view.n < C) for (const [i, j] of T.edges) getArc(i, j); // make rerouted arcs on demand

  // rings
  const ringOn = view.rings ?? 0;
  rings.forEach(([a, b], k) => {
    const ph = (shared.uTime.value * 0.6 + k * 0.25) % 1;
    a.material.opacity = ringOn * 0.9; a.scale.setScalar(1 + 0.15 * Math.sin(shared.uTime.value * 3 + k));
    b.material.opacity = ringOn * 0.6 * (1 - ph); b.scale.setScalar(1 + ph * 1.3);
  });
}

// ───────────────────────────────────────────────────────────── camera rigs
const sph = (az, el, dist) => { // az 0 = facing the nose (scene -z), 90 = viewer on head's left
  const a = THREE.MathUtils.degToRad(az), e = THREE.MathUtils.degToRad(el);
  return new THREE.Vector3(-Math.sin(a) * Math.cos(e) * dist, Math.sin(e) * dist, -Math.cos(a) * Math.cos(e) * dist).add(LOOK);
};
function camKeys(keys, t) {
  let k = 0; while (k < keys.length - 2 && t > keys[k + 1].t) k++;
  const A = keys[k], B = keys[k + 1], u = ease((t - A.t) / (B.t - A.t));
  return [A.az + (B.az - A.az) * u, A.el + (B.el - A.el) * u, A.d + (B.d - A.d) * u];
}

// ───────────────────────────────────────────────────────────── the director (tour + video)
const HB = D.headband, BAND = HB.electrodes;
const TOUR_LEN = 30;
const VIDEO_DIST = +(Q.get('dist') || 1.95), VIDEO_SHIFT = new THREE.Vector3(0, -+(Q.get('shift') || 0.62), 0), ZERO = new THREE.Vector3();
// camera angles aimed at what the data says matters (constellation / headband centroids)
function aimAt(ids, w) {
  const c = new THREE.Vector3();
  ids.forEach((e, k) => c.addScaledVector(EP[e], w ? w[k] : 1));
  c.normalize();
  return { az: THREE.MathUtils.radToDeg(Math.atan2(-c.x, -c.z)), el: THREE.MathUtils.clamp(THREE.MathUtils.radToDeg(Math.asin(c.y)), 8, 50) };
}
const topNodes = g => { const w = D.constellations[g].nodes; const ids = [...w.keys()].sort((a, b) => w[b] - w[a]).slice(0, 8); return [ids, ids.map(i => w[i])]; };
const aimHear = aimAt(...topNodes('hear')), aimSee = aimAt(...topNodes('see')), aimBand = aimAt(BAND);
function unwrap(keys) { for (let k = 1; k < keys.length; k++) { while (keys[k].az - keys[k - 1].az > 180) keys[k].az -= 360; while (keys[k].az - keys[k - 1].az < -180) keys[k].az += 360; } return keys; }
const CAM = unwrap([
  { t: 0, az: 35, el: 12, d: 6.4 }, { t: 3.5, az: 50, el: 16, d: 5.4 },
  { t: 9.2, az: aimHear.az - 40, el: 18, d: 5.2 },
  { t: 11, az: aimHear.az - 8, el: aimHear.el * 0.6, d: 4.8 }, { t: 14.6, az: aimHear.az + 8, el: aimHear.el * 0.6, d: 4.8 },
  { t: 16.2, az: aimSee.az - 8, el: aimSee.el * 0.7 + 6, d: 4.9 }, { t: 19.6, az: aimSee.az + 8, el: aimSee.el * 0.7 + 6, d: 4.9 },
  { t: 21.5, az: aimSee.az + 40, el: 38, d: 5.5 }, { t: 26.2, az: aimBand.az - 25, el: aimBand.el * 0.8 + 12, d: 5.3 },
  { t: 30, az: aimBand.az + 10, el: aimBand.el * 0.8 + 10, d: 4.9 },
]);
function director(t) {
  const v = { group: 'all', n: C, strategy: 'greedy', stim: null, grow: 1, show: 1, pulse: 1, glow: 0.5, rings: 0, sel: null };
  const out = { view: v, cap: ['', '', 0], cam: camKeys(CAM, t), reveal: -9, cortex: 0.16, drop: false, stimUI: null, labels: [] };
  // 0-3.5 scan the head in
  out.reveal = 1.25 - ease(t / 3.4) * 2.9;
  out.cortex = 0.24 * ease((t - 1.5) / 2);
  v.show = e => ease((t - 2.6 - (1.0 - (EP[e].y + 0.3)) * 0.9) / 0.35);
  v.grow = ease((t - 3.8) / 2.2);
  v.pulse = ease((t - 5) / 1.5);
  if (t < 3.5) out.cap = ['EEG · tones & checkerboards', 'A head, as <b>70,000</b> points of light', ease(t - 0.6)];
  else if (t < 6.4) out.cap = ['60 EEG electrodes', 'Each one read by a <b>frozen brain foundation model</b>', ease((t - 3.6) * 2) * (1 - ease((t - 6.1) * 3))];
  else if (t < 9.4) out.cap = ['Graph attention network', 'It learns which links <b>matter</b>', ease((t - 6.4) * 2) * (1 - ease((t - 9.1) * 3))];
  if (t >= 9.4 && t < 15.6) {   // hearing
    const s = t - 9.6; v.group = 'hear'; v.stim = -0.2 + ((s % 3.0) / 3.0) * 1.0; v.glow = 1;
    out.stimUI = { group: 'hear', tt: v.stim };
    out.cap = ['Hearing a tone', 'The <b style="color:var(--hear)">hearing constellation</b>', ease((t - 9.5) * 2) * (1 - ease((t - 15.3) * 3))];
  }
  if (t >= 15.6 && t < 20.4) {  // seeing
    const s = t - 15.8; v.group = 'see'; v.stim = -0.2 + ((s % 3.0) / 3.0) * 1.0; v.glow = 1;
    out.stimUI = { group: 'see', tt: v.stim };
    out.cap = ['Seeing a checkerboard', 'The <b style="color:var(--see)">seeing constellation</b>', ease((t - 15.7) * 2) * (1 - ease((t - 20.1) * 3)), 'var(--see)'];
  }
  if (t >= 20.4) {              // dropout 60 -> 4
    const u = ease((t - 20.8) / 5.6);
    v.n = Math.max(4, Math.round(C - u * (C - 4))); out.drop = true;
    v.pulse = 0.8;
    if (t < 26.6) out.cap = ['Dropout', 'Switch electrodes off, <b>one by one</b>', ease((t - 20.5) * 2) * (1 - ease((t - 26.3) * 3))];
    else {
      v.rings = ease((t - 26.6) * 1.5); v.sel = BAND; out.labels = BAND;
      out.cap = ['The best 4-electrode headband · retrained', `<b>${pct(HB.hv_acc)}%</b> hearing vs seeing · <b>${pct(HB.acc)}%</b> 4-way`, ease((t - 26.7) * 2)];
    }
  }
  return out;
}

function startTour() {
  state.tour = true; state.tourT = 0; controls.enabled = false; controls.autoRotate = false;
  document.querySelectorAll('#modes button').forEach(b => b.classList.toggle('on', b.dataset.mode === 'tour'));
  $('chips').style.display = 'none'; $('statsCard').style.display = 'none';
}
function stopTour() {
  if (!state.tour) return;
  state.tour = false; controls.enabled = true; controls.autoRotate = true;
  caption('', '', 0); $('dropCard').style.display = 'none'; $('stim').style.display = 'none';
  head.material.uniforms.uReveal.value = -9; cortex.material.uniforms.uOpacity.value = 0.24;
  setGauge(C, 'greedy');
}
renderer.domElement.addEventListener('pointerdown', () => { if (state.tour) setMode('explore'); });

function runDirector(t, dt) {
  const o = director(t);
  head.material.uniforms.uReveal.value = o.reveal;
  cortex.material.uniforms.uOpacity.value = o.cortex;
  applyTargets(frameTargets(o.view), o.view, dt);
  const [az, el, dd] = o.cam;
  camera.position.copy(sph(az, el, dd * (VIDEO ? VIDEO_DIST : 1.08)).add(VIDEO ? VIDEO_SHIFT : ZERO)); camera.lookAt(VIDEO ? LOOK.clone().add(VIDEO_SHIFT) : LOOK);
  caption(o.cap[0], o.cap[1], o.cap[2], o.cap[3]);
  $('dropCard').style.display = o.drop ? '' : 'none';
  if (o.drop) { $('dropTitle').textContent = 'Smart greedy removal'; setGauge(o.view.n, 'greedy'); }
  $('stim').style.display = o.stimUI ? 'flex' : 'none';
  if (o.stimUI) { setStimIconOnce(o.stimUI.group); stimBar(o.stimUI.tt); }
  showLabels(o.labels);
}
let lastIcon = '';
function setStimIconOnce(g) { if (g !== lastIcon) { setStimIcon(g); lastIcon = g; } }
function stimBar(tt) {
  $('stimProg').style.width = `${(tt + 0.2) * 100}%`;
  $('stimNow').textContent = `${Math.round(tt * 1000)} ms`;
}

// ───────────────────────────────────────────────────────────── interactive loop
function interactive(dt) {
  const m = state.mode;
  const view = { group: state.group, n: C, strategy: state.strategy, stim: null, glow: 0.55, pulse: 1, rings: 0, sel: null };
  let labels = [];
  if (m === 'stimulus') {
    state.stimT = (state.stimT + dt) % 4.4;                   // 1 s of brain time, slowed 4x, + a pause
    view.stim = Math.min(0.8, -0.2 + state.stimT / 4.0); view.glow = 1;
    stimBar(view.stim);
  }
  if (m === 'dropout') {
    if (!state.scrub) { state.dropT += dt; state.n = Math.max(4, Math.round(C - Math.max(0, state.dropT - 0.6) * 7)); }
    view.n = state.n; view.group = 'all';
    $('slider').value = state.n;
    $('dropTitle').textContent = state.strategy === 'greedy' ? 'Smart greedy removal' : 'Random removal';
    setGauge(state.n, state.strategy);
    if (state.n <= 4) { const ids = keptAt(state.strategy, state.n); view.sel = ids; labels = ids; view.rings = state.strategy === 'greedy' && state.n === 4 ? 1 : 0; }
  }
  applyTargets(frameTargets(view), view, dt);
  if (state.hover >= 0) labels = [...new Set([...labels, state.hover])];
  showLabels(labels);
}

// ───────────────────────────────────────────────────────────── main loop
let last = performance.now(), simT = 0;
function onResize() {
  if (VIDEO) return;
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight); composer.setSize(innerWidth, innerHeight);
  shared.uPR.value = renderer.getPixelRatio() * innerHeight / 1000;
}
addEventListener('resize', onResize);
addEventListener('keydown', e => { if (e.key === 'Escape') setMode('explore'); });

function tick(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now; simT += dt;
  shared.uTime.value = simT;
  if (state.tour) {
    state.tourT += dt; runDirector(state.tourT, dt);
    if (state.tourT > TOUR_LEN + 1.5) setMode('explore');
  } else { interactive(dt); controls.update(); }
  updateHover();
  composer.render();
  requestAnimationFrame(tick);
}

setGroup('all'); setGauge(C, 'greedy');
if (VIDEO) $('loading').remove(); else { $('loading').style.opacity = 0; setTimeout(() => $('loading').remove(), 900); }

if (VIDEO) {
  // deterministic frame-by-frame rendering driven by the recorder
  let lastT = 0;
  window.__duration = TOUR_LEN;
  window.__render = t => {
    const dt = Math.max(0, t - lastT); lastT = t;
    shared.uTime.value = t;
    runDirector(t, dt);
    composer.render();
    return true;
  };
  window.__ready = true;
} else {
  camera.position.copy(sph(35, 14, 6.0));
  requestAnimationFrame(tick);
  if (Q.has('tour')) startTour();
  if (Q.get('mode')) setMode(Q.get('mode'));
  if (Q.get('group')) setGroup(Q.get('group'));
}
