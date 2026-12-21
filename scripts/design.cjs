// Draw the transparent titles and original seat-selection animation over the edit.
// Render at exact frame times so previews and final exports use the same artwork.
const fs = require('node:fs');
const path = require('node:path');
const { once } = require('node:events');
const { createCanvas, GlobalFonts, loadImage } = require('@napi-rs/canvas');
const QR = require('qrcode');
const edit = require('../edit.json');
const root = path.resolve(__dirname, '..');
const brand = (name) => path.join(root, 'assets', 'brand', name);
for (const [file, name] of [
  ['manrope-800', 'ManropeHeavy'],
  ['manrope-600', 'ManropeBook'],
  ['dm-mono-500', 'DMTech'],
]) {
  if (!GlobalFonts.registerFromPath(brand(file + '.ttf'), name)) throw Error('Missing font ' + file);
}
const C = {
  void: '#02050A',
  white: '#F5F7FF',
  muted: '#A9B4C9',
  ice: '#02D8FF',
  blue: '#3758FF',
  amber: '#FFCA62',
};
const wide = process.argv[2] === 'wide';
const W = wide ? 1920 : 1080,
  H = wide ? 1080 : 1920;
const panel = 1318;
const canvas = createCanvas(W, H),
  g = canvas.getContext('2d');
const { fps, scenes, taps, captions } = edit;
const clamp = (x) => Math.min(1, Math.max(0, x));
const rise = (x) => 1 - Math.pow(1 - clamp(x), 3);
const eased = (t, at, length = 0.35) => rise((t - at) / length);
const tau = Math.PI * 2;
const short = process.argv[2] === '15s';
const total = short
  ? edit.short.reduce((sum, s) => sum + s.frames, 0)
  : Math.round((scenes.at(-1).start + scenes.at(-1).duration) * fps);
let master, code;
function scope(draw) {
  g.save();
  draw();
  g.restore();
}
function fade(a, draw) {
  if (a > 0)
    scope(() => {
      g.globalAlpha *= clamp(a);
      draw();
    });
}
function move(x, y, s, draw) {
  scope(() => {
    g.translate(x, y);
    g.scale(s, s);
    draw();
  });
}
function rect(x, y, w, h, c, r = 0, border = null, bw = 1) {
  g.beginPath();
  g.roundRect(x, y, w, h, r);
  if (c) {
    g.fillStyle = c;
    g.fill();
  }
  if (border) {
    g.lineWidth = bw;
    g.strokeStyle = border;
    g.stroke();
  }
}
function line(x, y, u, v, c, width = 1) {
  g.beginPath();
  g.lineWidth = width;
  g.strokeStyle = c;
  g.moveTo(x, y);
  g.lineTo(u, v);
  g.stroke();
}
function circle(x, y, r, c, border = null, bw = 2) {
  if (r <= 0) return;
  g.beginPath();
  g.arc(x, y, r, 0, tau);
  if (c) {
    g.fillStyle = c;
    g.fill();
  }
  if (border) {
    g.strokeStyle = border;
    g.lineWidth = bw;
    g.stroke();
  }
}
function font(size, family = 'ManropeHeavy', track = 0) {
  g.font = size + 'px ' + family;
  g.letterSpacing = track + 'px';
  g.textBaseline = 'alphabetic';
  g.textAlign = 'left';
}
function text(value, x, y, size, color = C.white, align = 'left', family = 'ManropeHeavy', tracking = 0) {
  font(size, family, tracking);
  g.textAlign = align;
  g.fillStyle = color;
  g.fillText(value, x, y);
}
function mono(str, x, y, size = 25, color = C.muted, align = 'left', track = 2.1) {
  text(str, x, y, size, color, align, 'DMTech', track);
}
function grad(x1, y1, x2, y2, stops) {
  const a = g.createLinearGradient(x1, y1, x2, y2);
  for (const [at, c] of stops) a.addColorStop(at, c);
  return a;
}
function light(x, y, r, c) {
  const glow = g.createRadialGradient(x, y, 2, x, y, r);
  glow.addColorStop(0, c);
  glow.addColorStop(1, 'rgba(0,9,40,0)');
  g.fillStyle = glow;
  g.fillRect(x - r, y - r, r * 2, r * 2);
}
function logo(x, y, w) {
  g.drawImage(master, x, y, w, (w * 941) / 1672);
}
function stage(w = W, h = H, center = 0.5) {
  g.fillStyle = C.void;
  g.fillRect(0, 0, w, h);
  scope(() => {
    g.beginPath();
    g.rect(0, 0, w, h);
    g.clip();
    light(w * center, h * 0.6, Math.max(w, h) * 0.65, 'rgba(24,56,155,0.22)');
    light(w * 0.97, h * 0.13, Math.max(w, h) * 0.42, 'rgba(0,108,155,.09)');
  });
}
function speakerBadge() {
  // Keep the master artwork intact. The model's bottom-right watermark is separate.
  if (wide) {
    logo(86, 69, 182);
    mono('1122.ACADEMY', panel - 74, 125, 23, C.muted, 'right', 2);
  } else {
    logo(64, 95, 172);
  }
}
function label(str, x, y) {
  rect(x, y - 14, 52, 4, C.ice, 2);
  mono(str, x + 74, y - 3, 24, C.ice, 'left', 3);
}
function caption(t, cy) {
  const cue = captions.find(([a, b]) => t >= a && t < b);
  if (!cue) return;
  const [a, , copy, accent] = cue,
    lines = copy.split('|');
  const x = W / 2,
    s = wide ? 50 : 70,
    leading = wide ? 62 : 86;
  const dy = (1 - eased(t, a, 0.17)) * 13;
  scope(() => {
    const y = cy + dy;
    const widths = lines.map((l) => {
      font(s, 'ManropeHeavy', -1);
      return g.measureText(l).width;
    });
    if (Math.max(...widths) > W - 110) throw Error('Caption too wide: ' + copy);
    g.shadowBlur = 10;
    g.shadowColor = '#010610A8';
    g.shadowOffsetY = 4;
    lines.forEach((l, i) => {
      const base = y + (i - (lines.length - 1) / 2) * leading + s * 0.32;
      const start = x - widths[i] / 2;
      font(s, 'ManropeHeavy', -1);
      const idx = l.indexOf(accent);
      if (idx < 0) {
        g.fillStyle = C.white;
        g.fillText(l, start, base);
        return;
      }
      const before = l.slice(0, idx),
        after = l.slice(idx + accent.length);
      const mid = start + g.measureText(before).width;
      g.fillStyle = C.white;
      g.fillText(before, start, base);
      g.fillStyle = C.ice;
      g.fillText(accent, mid, base);
      g.fillStyle = C.white;
      g.fillText(after, mid + g.measureText(accent).width, base);
    });
  });
}
function wideCopy(t) {
  const beats = [
    [0, 'PROJECT TEST', ['Your app works', 'perfectly.']],
    [1.74, 'PROJECT TEST', ['Then someone', 'taps twice.']],
    [3.43, '1122 ACADEMY', ['Learn to code', 'by building.']],
    [6.31, '1122 ACADEMY', ['Build projects', 'with your peers.']],
    [17.5, 'WHO CAN APPLY', ['18 or older?', 'You can apply.']],
    [19.8, 'WHO CAN APPLY', ['No degree or coding', 'experience needed.']],
    [22.1, 'TUITION', ['No tuition', 'fees.']],
  ];
  const [start, heading, lines] = beats.filter((v) => t >= v[0]).at(-1);
  label(heading, 96, 351);
  let fs = 128;
  while (fs > 68) {
    font(fs, 'ManropeHeavy', -3);
    if (lines.every((l) => g.measureText(l).width < panel - 174)) break;
    fs -= 2;
  }
  lines.forEach((l, i) => {
    const z = eased(t, start + i * 0.05, 0.23);
    fade(0.62 + 0.38 * z, () =>
      text(
        l,
        90,
        520 + i * fs * 1.16 + (1 - z) * 33,
        fs,
        i === 1 ? C.ice : C.white,
        'left',
        'ManropeHeavy',
        -3,
      ),
    );
  });
  // A restrained, two-tap rhythm mirrors the interaction in the demonstration.
  const cx = 129,
    cy = 878;
  const title = t < 8.5 ? 'LEARNING BY DOING' : 'APPLY.1122.ACADEMY';
  circle(cx, cy, 24, null, '#295469', 2);
  circle(cx, cy, 8, C.ice);
  for (const tap of [2.29, 2.75, 17.81, 22.3]) {
    const p = clamp((t - tap) / 0.64);
    if (p > 0 && p < 1) fade(1 - p, () => circle(cx, cy, 20 + rise(p) * 51, null, C.ice, 3));
  }
  mono(title, 187, cy + 9, 25, C.muted, 'left', 2.4);
  rect(91, 984, panel - 184, 2, '#243347');
  rect(91, 984, (panel - 184) * (0.1 + (0.9 * t) / 24), 2, C.ice);
}
function presenter(t) {
  if (wide) {
    stage(panel, H, 0.27);
    wideCopy(t);
    line(panel - 1, 0, panel - 1, H, '#22425B', 2);
  } else {
    // Keep the contrast wash stable through speech pauses, clear of the AI mark.
    g.fillStyle = grad(0, 940, 0, 1850, [
      [0, '#02050A00'],
      [0.17, '#02050A1A'],
      [0.46, '#02050AB7'],
      [0.66, '#02050ACB'],
      [0.82, '#02050A85'],
      [1, '#02050A00'],
    ]);
    g.fillRect(0, 940, W, 910);
    caption(t, 1440);
  }
  speakerBadge();
}
// A bespoke curved row of theatre seats, viewed slightly from above.
function chair(x, y, sz, rotation, amount, bad, number) {
  move(x, y, sz, () => {
    g.rotate(rotation);
    const accent = bad ? C.amber : C.ice;
    if (amount > 0) fade(amount, () => light(0, 0, 111, bad ? '#FF9A382F' : '#0AE8FF47'));
    g.fillStyle = '#010813';
    g.beginPath();
    g.ellipse(0, 40, 47, 11, 0, 0, tau);
    g.fill();
    const body = grad(0, -52, 0, 21, [
      [0, '#274777'],
      [0.15, '#1E385B'],
      [1, '#0A152D'],
    ]);
    rect(-41, -51, 82, 81, body, [22, 22, 12, 12], '#395881', 1.5);
    rect(-35, -42, 70, 48, '#132948', [14, 14, 6, 6]);
    if (amount > 0)
      fade(amount, () => {
        rect(
          -41,
          -51,
          82,
          81,
          grad(0, -51, 0, 22, [
            [0, bad ? '#FFDA81' : '#84F8FF'],
            [1, bad ? '#E28B31' : '#00A4EF'],
          ]),
          [22, 22, 12, 12],
          accent,
          2,
        );
      });
    const arm = grad(0, -6, 0, 37, [
      [0, '#526B8D'],
      [0.1, '#304B73'],
      [1, '#172743'],
    ]);
    rect(-50, -5, 12, 43, arm, 6);
    rect(38, -5, 12, 43, arm, 6);
    rect(-36, 11, 72, 31, '#0E1E39', [9, 9, 14, 14], '#334F79', 1);
    rect(-36, 8, 72, 22, '#263F63', 9, '#405A80', 1);
    if (amount > 0)
      fade(amount, () => {
        rect(-36, 8, 72, 23, accent, 9);
        rect(-50, -5, 12, 43, accent, 5);
        rect(38, -5, 12, 43, accent, 5);
        mono(number, 0, -8, 25, C.void, 'center', 0);
      });
  });
}
function seatMap(t) {
  const fixed = t >= 5.3,
    played = t >= (fixed ? taps[2] : taps[0]);
  const duplicate = !fixed && t >= taps[1];
  const count = duplicate ? 2 : played ? 1 : 0;
  const selected = fixed ? eased(t, taps[2], 0.15) : eased(t, taps[0], 0.15);
  const second = fixed ? 0 : eased(t, taps[1], 0.14);
  const accent = duplicate ? C.amber : C.ice;
  // The arced light is the front edge of the stage.
  scope(() => {
    g.shadowBlur = 24;
    g.shadowColor = '#02D8FFB0';
    g.strokeStyle = grad(-383, 0, 383, 0, [
      [0, '#02D8FF00'],
      [0.25, '#4AE3FF'],
      [0.75, '#4AE3FF'],
      [1, '#02D8FF00'],
    ]);
    g.lineWidth = 4;
    g.beginPath();
    g.moveTo(-396, -207);
    g.quadraticCurveTo(0, -288, 396, -207);
    g.stroke();
  });
  mono('STAGE', 0, -279, 20, '#87ACC9', 'center', 6);
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 7; col++) {
      const id = row * 7 + col + 1;
      const dx = col - 3;
      const dx2 = dx * dx;
      const active = id === 11 ? selected : id === 12 ? second : 0;
      const enter = eased(t, 0.02 * row + 0.015 * Math.abs(dx), 0.38);
      const bounce = Math.sin((tau * active) / 2);
      const y = -138 + row * 124 - dx2 * 3.3 + 14 * (1 - enter) - 5 * bounce;
      fade(0.7 + enter * 0.3, () =>
        chair(
          dx * (113 + (row - 1) * 4),
          y,
          0.96 + 0.04 * row + 0.045 * bounce,
          -dx * 0.055,
          active,
          id === 12,
          String(id),
        ),
      );
    }
  }
  const tPress = taps.reduce((a, at) => Math.max(a, Math.sin(Math.PI * clamp((t - at + 0.065) / 0.16))), 0);
  move(0, 292, 1 - tPress * 0.045, () => {
    const bg =
      fixed && count
        ? '#133A4F'
        : grad(-218, 0, 218, 0, [
            [0, '#2544EC'],
            [1, '#426CFF'],
          ]);
    rect(-240, -55, 480, 110, bg, 55, fixed && count ? C.ice : null, 2);
    text(
      fixed && count ? 'Seat reserved' : 'Book one seat',
      0,
      15,
      39,
      fixed && count ? C.ice : C.white,
      'center',
      'ManropeHeavy',
      -0.6,
    );
  });
  for (const at of taps) {
    const p = clamp((t - at) / 0.47);
    if (p > 0 && p < 1)
      fade(1 - p, () => {
        circle(176, 293, 8 + rise(p) * 75, null, C.white, 4);
        circle(176, 293, 10 + rise(p) * 21, '#FFFFFF67');
      });
  }
  const tapTimes = fixed ? taps.slice(2) : taps.slice(0, 2);
  const u = eased(t, tapTimes[0] - 0.56, 0.48) - eased(t, tapTimes[1] + 0.36, 0.42);
  if (u > 0)
    fade(u, () =>
      move(176 + (1 - u) * 120, 293 + 95 * (1 - u), 1 - tPress * 0.22, () => {
        g.rotate(-0.22);
        g.beginPath();
        g.moveTo(0, 0);
        g.lineTo(4, 51);
        g.lineTo(18, 40);
        g.lineTo(31, 64);
        g.lineTo(42, 57);
        g.lineTo(29, 35);
        g.lineTo(46, 32);
        g.closePath();
        g.lineWidth = 3;
        g.strokeStyle = C.void;
        g.stroke();
        g.fillStyle = '#FFFFFF';
        g.fill();
      }),
    );
  const key = duplicate ? '2 seats reserved' : count === 1 ? '1 seat reserved' : '1 seat requested';
  text(key, 0, 435, 41, accent, 'center', 'ManropeHeavy', -0.4);
  if (fixed && t > 6.53) {
    fade(eased(t, 6.53, 0.16), () => mono('REPEAT TAP IGNORED', 0, 492, 22, C.muted, 'center', 2.5));
  }
}
function demo(t) {
  stage(W, H, wide ? 0.72 : 0.5);
  const fixed = t >= 5.3,
    bad = !fixed && t >= taps[1];
  const from = fixed ? 5.3 : bad ? taps[1] : 0;
  const progress = eased(t, from, 0.24);
  const labelText = fixed ? 'RETEST' : 'PEER REVIEW';
  const headline = bad ? 'Two seats?' : fixed ? 'One seat.' : 'One seat.';
  const str = bad ? C.amber : C.ice;
  if (wide) {
    logo(86, 69, 182);
    label(labelText, 96, 316);
    text('One guest.', 90, 480, 121, C.white, 'left', 'ManropeHeavy', -3.2);
    text(headline, 90, 620 + (1 - progress) * 17, 121, str, 'left', 'ManropeHeavy', -3.2);
    move(1382, 405, 0.99, () => seatMap(t));
    const cue = captions.find(([a, b]) => t + scenes[1].start >= a && t + scenes[1].start < b);
    if (cue)
      cue[2]
        .split('|')
        .forEach((l, i) => text(l, 95, 828 + i * 63, 47, C.white, 'left', 'ManropeBook', -0.5));
  } else {
    logo(64, 95, 172);
    mono(labelText, 1006, 155, 25, C.ice, 'right', 2);
    text('One guest.', 540, 348, 108, C.white, 'center', 'ManropeHeavy', -3);
    text(headline, 540, 467 + (1 - progress) * 17, 108, str, 'center', 'ManropeHeavy', -3);
    move(540, 855, 0.96, () => seatMap(t));
    caption(t + scenes[1].start, 1500);
  }
}
function qr(x, y, px) {
  const n = code.modules.size;
  const size = (n + 8) * px;
  rect(x, y, size, size, '#FFFFFF', 12);
  g.fillStyle = C.void;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++)
      if (code.modules.get(i, j)) g.fillRect(x + (4 + j) * px, y + (4 + i) * px, px, px);
}
function cta(t) {
  stage(W, H, wide ? 0.74 : 0.5);
  const p = eased(t, 0, 0.36);
  if (wide) {
    logo(120, 190, 420);
    text('Start with the', 130, 584, 104, C.white, 'left', 'ManropeHeavy', -3);
    text('online games.', 130, 705, 104, C.white, 'left', 'ManropeHeavy', -3);
    text('1122.academy', 131, 872 + (1 - p) * 14, 76, C.ice, 'left', 'ManropeHeavy', -1.3);
    const px = 12,
      size = (code.modules.size + 8) * px;
    qr(1455 - size / 2, 521 - size / 2, px);
    mono('SCAN TO APPLY', 1455, 521 + size / 2 + 65, 25, C.white, 'center', 3);
    mono('AI PRESENTER  /  VIDU S3', 1786, 1005, 20, C.muted, 'right', 1.5);
  } else {
    // A pair of offset arcs echo the two taps in the story.
    for (let i = 0; i < 2; i++) {
      const radius = 630 + i * 77 + 16 * Math.sin(t * 1.3 + i);
      circle(W / 2, 839, radius, null, i ? '#0A1D34' : '#122C4D', 2);
    }
    logo(265, 449, 550);
    text('Start with the', 540, 967, 85, C.white, 'center', 'ManropeHeavy', -2);
    text('online games.', 540, 1066, 85, C.white, 'center', 'ManropeHeavy', -2);
    text('1122.academy', 540, 1261 + (1 - p) * 20, 94, C.ice, 'center', 'ManropeHeavy', -2);
    mono('AI PRESENTER  /  VIDU S3', 540, 1574, 23, C.muted, 'center', 2.3);
  }
}
function render(n) {
  g.clearRect(0, 0, W, H);
  if (short) {
    for (const cut of edit.short) {
      if (n < cut.frames) {
        n += cut.first + scenes.find((s) => s.id === cut.id).start * fps;
        break;
      }
      n -= cut.frames;
    }
  }
  const t = n / fps;
  if (t >= scenes[3].start) cta(t - scenes[3].start);
  else if (t >= scenes[1].start && t < scenes[2].start) demo(t - scenes[1].start);
  else presenter(t);
}
async function main() {
  master = await loadImage(brand('1122-beor-be.png'));
  code = QR.create(edit.url, { errorCorrectionLevel: 'M' });
  if (!['vertical', 'wide', '15s'].includes(process.argv[2])) throw Error('Choose vertical, wide or 15s');
  if (process.argv[3] === '--stills') {
    for (const t of process.argv.slice(4).map(Number)) {
      render(Math.round(t * fps));
      fs.writeFileSync(
        path.join(root, '.work', process.argv[2] + '-' + t + '.png'),
        canvas.toBuffer('image/png'),
      );
    }
  } else {
    for (let n = 0; n < total; n++) {
      render(n);
      const img = g.getImageData(0, 0, W, H);
      if (!process.stdout.write(Buffer.from(img.data.buffer))) await once(process.stdout, 'drain');
    }
  }
}
main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
