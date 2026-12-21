// Original 120 BPM electric-piano motif. Mono-compatible stereo mix, no samples.
const fs = require('node:fs');
const edit = require('../edit.json');
const sr = 48000;
const short = process.argv[3] === 'short';
const length = short
  ? edit.short.reduce((sum, shot) => sum + shot.frames, 0) / edit.fps
  : edit.scenes.at(-1).start + edit.scenes.at(-1).duration;
const n = Math.round(length * sr);
const L = new Float32Array(n),
  R = new Float32Array(n);
const tau = 2 * Math.PI;
let seq = 1122;
function rand() {
  seq = (Math.imul(1664525, seq) + 1013904223) >>> 0;
  return seq / 2147483648 - 1;
}
function sound(at, duration, pan, value) {
  const start = Math.round(at * sr),
    frames = Math.round(duration * sr);
  const gains = [Math.cos(((pan + 1) * Math.PI) / 4), Math.sin(((pan + 1) * Math.PI) / 4)];
  for (let i = 0; i < frames && start + i < n; i++) {
    const a = value(i / sr) * Math.min(1, i / 45, (frames - i) / 145);
    L[start + i] += gains[0] * a;
    R[start + i] += gains[1] * a;
  }
}
function note(at, midi, amp, pan, decay = 0.53) {
  const omega = tau * 440 * Math.pow(2, (midi - 69) / 12);
  sound(at, Math.min(3.3, 5 * decay), pan, (t) => {
    const x = omega * t;
    const tine = Math.exp(-t * 8) * 0.58 * Math.sin(2.005 * x);
    return (
      amp *
      (1 - Math.exp(-t * 132)) *
      Math.exp(-t / decay) *
      (0.7 * Math.sin(x + tine) + 0.22 * Math.sin(0.998 * x + 0.06) + 0.08 * Math.sin(3 * x + 0.2))
    );
  });
}
const voicings = [
  [38, 54, 57, 61, 64],
  [45, 52, 56, 59, 64],
  [42, 52, 57, 61, 64],
  [40, 52, 56, 59, 62],
  [38, 54, 57, 61, 64],
  [45, 52, 56, 59, 64],
  [42, 52, 57, 61, 64],
  [40, 52, 56, 59, 62],
  [38, 54, 57, 61, 64],
  [42, 52, 57, 61, 64],
  [45, 52, 56, 59, 64],
  [40, 52, 56, 59, 62],
  [38, 54, 57, 61, 64],
  [45, 52, 57, 59, 61],
];
if (short) voicings.splice(6, 8, voicings[12], voicings[13]);
voicings.forEach((c, bar) => {
  const t = bar * 2;
  note(t, c[0], 0.18, 0, 0.69);
  for (let j = 1; j < 5; j++) note(t + 0.011 * j, c[j], 0.058, -0.55 + 0.25 * j, 0.6 + j * 0.055);
  if (bar > 0 && bar < voicings.length - 2) {
    note(t + 0.758, c[3], 0.071, 0.32, 0.28);
    note(t + 1.257, c[2], 0.062, -0.25, 0.26);
    if (bar % 2 === 1) note(t + 1.755, c[4], 0.04, -0.18, 0.18);
  }
  if (bar >= 2 && bar < voicings.length - 2) {
    for (let k = 0; k < 2; k++) {
      sound(
        t + k,
        0.32,
        0,
        (x) => 0.175 * Math.sin(tau * (52 * x + 1.45 * (1 - Math.exp(-x * 50)))) * Math.exp(-x * 15),
      );
      sound(t + 0.5 + k, 0.093, 0.16, (x) => 0.038 * rand() * Math.exp(-x * 35));
    }
    for (let k = 0; k < 4; k++) {
      let prev = 0;
      sound(t + 0.25 + k * 0.5, 0.086, k % 2 ? -0.36 : 0.36, (x) => {
        const val = rand(),
          hi = val - prev;
        prev = val;
        return 0.011 * hi * Math.exp(-x * 50);
      });
    }
  }
});
const motif = short
  ? [
      [0.06, 69],
      [0.32, 73],
      [1.29, 76],
      [5, 73],
      [5.32, 69],
      [11.12, 69],
      [11.38, 73],
      [12, 76],
      [14, 69],
    ]
  : [
      [0.06, 69],
      [0.32, 73],
      [1.29, 76],
      [8.5, 69],
      [8.78, 73],
      [17.48, 66],
      [17.74, 69],
      [24.01, 69],
      [24.275, 73],
      [24.78, 76],
      [26.02, 73],
      [26.34, 69],
    ];
for (const [t, m] of motif) {
  note(t, m, 0.085, 0.21, 0.39);
}
for (let i = 0; i < n; i++) {
  if (i >= 13031) L[i] += 0.145 * R[i - 13031];
  if (i >= 16481) R[i] += 0.135 * L[i - 16481];
}
// A soft button sound on contact. The duplicate gets a lower reply.
if (!short)
  for (const [k, at] of edit.taps.entries()) {
    sound(
      edit.scenes[1].start + at,
      0.075,
      k % 2 ? 0.16 : -0.16,
      (x) => 0.47 * Math.exp(-x * 85) * (0.85 * Math.sin(tau * (1100 * x - 3300 * x * x)) + 0.15 * rand()),
    );
  }
if (!short) {
  note(11.34, 59, 0.2, 0.15, 0.2);
  note(11.47, 54, 0.19, 0.15, 0.24);
  note(15.28, 73, 0.17, -0.18, 0.21);
  note(15.45, 76, 0.14, 0.18, 0.29);
}
const out = Buffer.alloc(n * 8);
for (let i = 0; i < n; i++) {
  const scale = Math.min(1, i / (0.055 * sr), (n - i) / (0.67 * sr));
  out.writeFloatLE(L[i] * scale, i * 8);
  out.writeFloatLE(R[i] * scale, i * 8 + 4);
}
fs.writeFileSync(process.argv[2], out);
