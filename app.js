import {
  HandLandmarker,
  FilesetResolver,
  DrawingUtils
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

/* =====================================================================
   Người Sét (vinhvinh) - hiệu ứng điện, quét 2 tay
   Toàn bộ JavaScript nằm trong file này. Các phần:
   1) Cấu hình   2) Công cụ nhỏ   3) Nhận diện cử chỉ
   4) Hiệu ứng: điện bàn tay, điện giữa 2 tay, cầu điện, chữ điện
   5) Camera + AI + vòng lặp chính
   ===================================================================== */

/* ===================== 1) CẤU HÌNH ===================== */
const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// Nhãn Trái/Phải có thể bị ngược do camera trước. Nếu thấy sai, đổi true thành false.
const SWAP_HANDEDNESS = true;

// Chữ hiện bằng điện khi giơ 2 ngón. Muốn dài hơn, ví dụ: "vinh chất vl !"
const WRITE_TEXT = "vinh";

// Các ngưỡng nhận diện cử chỉ (chỉnh ở đây nếu nhận diện chưa chuẩn)
const GESTURE = {
  FINGER_RATIO: 1.12, // ngón duỗi nếu đầu ngón xa cổ tay hơn khớp giữa x số này (tăng = khó duỗi hơn)
  THUMB_RATIO: 0.7,   // ngón cái duỗi nếu đầu ngón cái cách gốc ngón trỏ > số này x cỡ lòng bàn tay
  HOLD_FRAMES: 5,     // số khung hình giữ cử chỉ trước khi tính (khoảng 0,15 giây)
  OTHER_FRAMES: 12,   // cử chỉ "khác" phải giữ lâu hơn mới làm hiệu ứng tắt
  LOST_FRAMES: 20     // mất tay quá số khung này thì coi như đã bỏ tay xuống
};

// Các thông số hiệu ứng điện
const ELECTRIC = {
  BUILD_TIME: 2.5,     // giây để điện lan khắp bàn tay khi giơ 5 ngón
  CLOSE_RANGE: 3.2,    // tia điện giữa 2 tay bắt đầu kéo vào nhau khi đầu ngón cách nhau < số này x cỡ bàn tay
  SMALL_ORB_TIME: 2.2, // giây để cầu điện (1 ngón) to lên rồi nổ
  GIANT_ORB_TIME: 3.5, // giây để cầu điện khổng lồ (4 ngón) to hết cỡ
  GIANT_ORB_SIZE: 0.3, // bán kính cầu khổng lồ = số này x cạnh ngắn của khung hình
  WRITE_SECONDS: 1.8   // giây để chữ được viết xong
};

const GESTURE_LABELS = {
  none: "--", fist: "nắm tay", one: "1 ngón", two: "2 ngón",
  three: "3 ngón", four: "4 ngón", five: "5 ngón", other: "khác"
};

/* ===================== 2) CÔNG CỤ NHỎ ===================== */
const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const stageEl = document.getElementById("stage");
const statusEl = document.getElementById("status");
const messageEl = document.getElementById("message");
const handEl = document.getElementById("hand");
const gestureEl = document.getElementById("gesture");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const rand = (a, b) => a + Math.random() * (b - a);
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);
const easeInOut = (t) => t * t * (3 - 2 * t);

// Tạo sẵn một "đốm sáng" mờ để vẽ nhanh hơn trên iPhone
function makeGlowSprite(size, stops) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d");
  const grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  stops.forEach(([o, col]) => grad.addColorStop(o, col));
  g.fillStyle = grad;
  g.fillRect(0, 0, size, size);
  return c;
}
function drawSprite(sprite, x, y, radius, alpha) {
  if (radius <= 0) return;
  ctx.globalAlpha = clamp(alpha, 0, 1);
  ctx.drawImage(sprite, x - radius, y - radius, radius * 2, radius * 2);
}
// Canvas đang bị lật gương bằng CSS, nên chữ phải lật ngược lại để đọc được
function drawUnmirrored(fn) {
  ctx.save();
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  fn();
  ctx.restore();
}

// Tạo đường gấp khúc kiểu tia sét từ (x1,y1) đến (x2,y2)
function boltPoints(x1, y1, x2, y2, segs, jit) {
  const pts = [{ x: x1, y: y1 }];
  const dx = x2 - x1, dy = y2 - y1;
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len, ny = dx / len;
  for (let i = 1; i < segs; i++) {
    const f = i / segs;
    const o = (Math.random() - 0.5) * 2 * jit * Math.sin(Math.PI * f);
    pts.push({ x: x1 + dx * f + nx * o, y: y1 + dy * f + ny * o });
  }
  pts.push({ x: x2, y: y2 });
  return pts;
}
// Vẽ tia sét: một nét rộng mờ (quầng sáng) + một nét mảnh sáng (lõi)
function strokeBolt(pts, hue, width, alpha) {
  ctx.globalAlpha = 1;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
  ctx.strokeStyle = `hsla(${hue},100%,60%,${alpha * 0.35})`;
  ctx.lineWidth = width * 3.5;
  ctx.stroke();
  ctx.strokeStyle = `hsla(${hue},100%,92%,${alpha})`;
  ctx.lineWidth = width;
  ctx.stroke();
}

/* ===================== 3) NHẬN DIỆN CỬ CHỈ ===================== */
function analyzeHand(landmarks) {
  const p = landmarks.map((l) => ({ x: l.x * canvas.width, y: l.y * canvas.height }));
  const palmSize = dist(p[0], p[9]) || 1;
  const pairs = [[8, 6], [12, 10], [16, 14], [20, 18]];
  let count = 0;
  for (const [tip, pip] of pairs) {
    if (dist(p[0], p[tip]) > dist(p[0], p[pip]) * GESTURE.FINGER_RATIO) count++;
  }
  const thumbOut = dist(p[4], p[5]) > palmSize * GESTURE.THUMB_RATIO;

  let name = "other";
  if (count === 0) name = "fist";
  else if (count === 1) name = "one";
  else if (count === 2) name = "two";
  else if (count === 3) name = "three";
  else if (count === 4) name = thumbOut ? "five" : "four";

  const ids = [0, 5, 9, 13, 17];
  const center = {
    x: ids.reduce((s, i) => s + p[i].x, 0) / ids.length,
    y: ids.reduce((s, i) => s + p[i].y, 0) / ids.length
  };
  let dx = p[8].x - p[5].x, dy = p[8].y - p[5].y;
  const len = Math.hypot(dx, dy) || 1;
  dx /= len; dy /= len;

  return {
    name, count, thumbOut, center, palmSize,
    fingers: count + (thumbOut ? 1 : 0),         // tổng số ngón đang duỗi
    points: p,                                   // cả 21 điểm (pixel)
    tip: p[8],                                   // đầu ngón trỏ
    dir: { x: dx, y: dy },                       // hướng ngón trỏ
    tips: [p[4], p[8], p[12], p[16], p[20]]      // 5 đầu ngón tay
  };
}

// Giữ cử chỉ ổn định vài khung hình để tránh nhấp nháy
function createGestureTracker() {
  let stable = "none", candidate = "none", candCount = 0, lost = 0;
  return {
    update(name) {
      const prev = stable;
      if (name === null) {
        lost++;
        candidate = "none";
        candCount = 0;
        if (lost > GESTURE.LOST_FRAMES) stable = "none";
      } else {
        lost = 0;
        if (name === candidate) candCount++;
        else { candidate = name; candCount = 1; }
        const need = name === "other" ? GESTURE.OTHER_FRAMES : GESTURE.HOLD_FRAMES;
        if (candCount >= need) stable = name;
      }
      return { stable, prev, changed: stable !== prev };
    },
    reset() { stable = "none"; candidate = "none"; candCount = 0; lost = 0; },
    get stable() { return stable; }
  };
}

/* ===================== 4a) ĐIỆN TRÊN BÀN TAY (5 ngón / 3 ngón / 10 ngón) ===================== */
const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]
];
const TIP_IDS = [4, 8, 12, 16, 20];
const BASE_IDS = [2, 5, 9, 13, 17];

function createHandElectric() {
  let power = 0, target = 0, mode = "off", look = "blue";

  function hueFor(i, now) {
    if (look === "rainbow") return (now * 0.09 + i * 47) % 360; // đổi màu theo thời gian
    if (look === "surge") return rand(190, 290);
    return rand(195, 230);
  }

  return {
    // mode: off | blue (5 ngón) | rainbow (3 ngón) | surge (10 ngón)
    setMode(m) {
      mode = m;
      if (m !== "off") look = m;
      target = m === "blue" ? 1 : m === "rainbow" ? 1.2 : m === "surge" ? 2.2 : 0;
    },
    get power() { return power; },
    reset() { power = 0; target = 0; mode = "off"; },

    draw(now, dt, info) {
      if (power < target) {
        const up = mode === "surge" ? 4 : mode === "rainbow" ? 1.5 : 1 / ELECTRIC.BUILD_TIME;
        power = Math.min(target, power + up * dt);
      } else if (power > target) {
        power = Math.max(target, power - 2.5 * dt);
      }
      if (!info || power < 0.02) return;

      const u = info.palmSize, p = power, pts = info.points;
      const w = Math.max(1.5, u * 0.025);
      ctx.save();
      ctx.globalCompositeOperation = "lighter";

      // quầng sáng ở lòng bàn tay
      const h0 = look === "rainbow" ? (now * 0.09) % 360 : look === "surge" ? 250 : 210;
      const R = u * (1.4 + 0.5 * Math.min(p, 2));
      const g = ctx.createRadialGradient(info.center.x, info.center.y, 0, info.center.x, info.center.y, R);
      g.addColorStop(0, `hsla(${h0},100%,85%,${0.35 * Math.min(p, 1.5)})`);
      g.addColorStop(1, `hsla(${h0},100%,55%,0)`);
      ctx.globalAlpha = 1;
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(info.center.x, info.center.y, R, 0, 6.283);
      ctx.fill();

      // dòng điện chạy dọc các đốt xương bàn tay
      BONES.forEach((b, i) => {
        if (Math.random() < 0.55 * Math.min(p, 1.6)) {
          const a = pts[b[0]], c = pts[b[1]];
          strokeBolt(boltPoints(a.x, a.y, c.x, c.y, 4, u * 0.05 * (0.6 + 0.4 * p)), hueFor(i, now), w, 0.9);
        }
      });

      // tia điện bắn ra từ đầu các ngón
      for (let k = 0; k < 5; k++) {
        if (Math.random() < 0.5 * Math.min(p, 2)) {
          const tip = pts[TIP_IDS[k]], base = pts[BASE_IDS[k]];
          const ang = Math.atan2(tip.y - base.y, tip.x - base.x) + rand(-0.9, 0.9);
          const len = u * rand(0.25, 0.7) * (0.6 + 0.5 * p);
          const x2 = tip.x + Math.cos(ang) * len, y2 = tip.y + Math.sin(ang) * len;
          const hue = hueFor(k, now);
          strokeBolt(boltPoints(tip.x, tip.y, x2, y2, 5, len * 0.18), hue, w, 0.95);
          if (p > 1 && Math.random() < 0.4) {
            const fa = ang + rand(-0.8, 0.8);
            const mx = (tip.x + x2) / 2, my = (tip.y + y2) / 2;
            strokeBolt(boltPoints(mx, my, mx + Math.cos(fa) * len * 0.5, my + Math.sin(fa) * len * 0.5, 3, len * 0.08), hue, w * 0.8, 0.8);
          }
        }
      }

      // điện nhảy giữa các đầu ngón kề nhau
      for (let k = 0; k < 4; k++) {
        if (Math.random() < 0.25 * Math.min(p, 2)) {
          const a = pts[TIP_IDS[k]], c = pts[TIP_IDS[k + 1]];
          strokeBolt(boltPoints(a.x, a.y, c.x, c.y, 4, dist(a, c) * 0.25), hueFor(k + 2, now), w, 0.9);
        }
      }

      // thỉnh thoảng một tia chạy từ lòng bàn tay ra đầu ngón
      if (Math.random() < 0.35 * Math.min(p, 2)) {
        const tip = pts[TIP_IDS[Math.floor(Math.random() * 5)]];
        strokeBolt(boltPoints(info.center.x, info.center.y, tip.x, tip.y, 5, u * 0.12), hueFor(7, now), w * 1.2, 0.95);
      }
      ctx.restore();
    }
  };
}

/* ===================== 4b) ĐIỆN GIỮA 2 TAY (10 ngón) ===================== */
function createDuo() {
  const white = makeGlowSprite(64, [
    [0, "rgba(255,255,255,1)"], [0.4, "rgba(220,235,255,0.7)"], [1, "rgba(255,255,255,0)"]
  ]);
  let surge = false, flash = 0;

  return {
    setSurge(on) {
      if (on && !surge) flash = 1; // chớp sáng lúc điện bùng lên
      surge = on;
    },
    reset() { surge = false; flash = 0; },

    draw(now, dt, infoA, infoB) {
      if (flash > 0) {
        ctx.save();
        ctx.globalCompositeOperation = "lighter";
        ctx.globalAlpha = flash * 0.45;
        ctx.fillStyle = "rgb(190,210,255)";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.restore();
        flash = Math.max(0, flash - dt * 3.5);
      }
      if (!surge || !infoA || !infoB) return;

      const unit = (infoA.palmSize + infoB.palmSize) / 2;
      const R = ELECTRIC.CLOSE_RANGE * unit;
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      for (let i = 0; i < 5; i++) {
        for (let j = 0; j < 5; j++) {
          const a = infoA.tips[i], b = infoB.tips[j];
          const d = dist(a, b);
          const s = 1 - d / R; // 0 = xa, 1 = chạm nhau
          if (s <= 0) continue;
          const weight = i === j ? 1 : Math.abs(i - j) === 1 ? 0.5 : 0.2;
          if (Math.random() > s * weight * 1.4) continue;

          const hue = rand(190, 290);
          const width = Math.max(1.5, unit * (0.02 + 0.03 * s));
          const jit = d * 0.25 * (1 - 0.7 * s); // càng gần càng thẳng, như bị hút vào nhau
          if (s < 0.55) {
            // còn xa: mỗi đầu ngón vươn một đoạn về phía tay kia
            const f = 0.25 + 0.6 * s;
            strokeBolt(boltPoints(a.x, a.y, a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f, 4, jit), hue, width, 0.9);
            strokeBolt(boltPoints(b.x, b.y, b.x + (a.x - b.x) * f, b.y + (a.y - b.y) * f, 4, jit), hue, width, 0.9);
          } else {
            // đủ gần: hai đầu ngón nối liền bằng một tia điện
            strokeBolt(boltPoints(a.x, a.y, b.x, b.y, 6, jit), hue, width * 1.3, 1);
            if (s > 0.7) drawSprite(white, (a.x + b.x) / 2, (a.y + b.y) / 2, unit * 0.35 * s, 0.9);
          }
        }
      }
      ctx.restore();
    }
  };
}

/* ===================== 4c) CẦU ĐIỆN (1 ngón) và CẦU ĐIỆN KHỔNG LỒ (4 ngón) ===================== */
// opts: growTime (giây to lên), autoExplode (tự nổ khi đủ to), loop (nổ xong tụ lại), giant (cỡ khổng lồ)
function createElectricOrb(opts) {
  const { growTime, autoExplode, loop, giant } = opts;
  const EXPLODE_TIME = giant ? 2.2 : 1.3;
  const REST_TIME = 0.7;
  const FADE_TIME = giant ? 0.7 : 0.25;

  const blue = makeGlowSprite(128, [
    [0, "rgba(255,255,255,1)"], [0.2, "rgba(190,220,255,0.9)"],
    [0.5, "rgba(90,110,255,0.45)"], [1, "rgba(60,0,200,0)"]
  ]);
  const white = makeGlowSprite(64, [
    [0, "rgba(255,255,255,1)"], [0.4, "rgba(235,245,255,0.7)"], [1, "rgba(255,255,255,0)"]
  ]);

  let phase = "off", phaseStart = 0, wanted = false, hand = null;
  let x = 0, y = 0, r = 0, rMax = 80, fadeFrom = 0;
  let charge = [], chargeAcc = 0, sparks = [], boom = null, rays = [], sparkW = 2;

  function radiusMax() {
    if (giant) return Math.min(canvas.width, canvas.height) * ELECTRIC.GIANT_ORB_SIZE;
    return hand ? hand.palmSize * 0.8 : rMax;
  }
  function anchor(rad) {
    if (!hand) return null;
    if (giant) return { x: hand.center.x, y: hand.center.y - rad * 0.35 };
    const off = rad * 1.1 + hand.palmSize * 0.12;
    return { x: hand.tip.x + hand.dir.x * off, y: hand.tip.y + hand.dir.y * off };
  }
  function follow(rad, snap) {
    const a = anchor(rad);
    if (!a) return;
    const k = snap ? 1 : giant ? 0.2 : 0.35;
    x += (a.x - x) * k;
    y += (a.y - y) * k;
  }
  function startGrow(now) {
    rMax = radiusMax();
    phase = "grow"; phaseStart = now; charge = []; chargeAcc = 0;
    r = rMax * 0.08;
    follow(r, true);
  }
  function startFade(now) {
    phase = "fade"; phaseStart = now; fadeFrom = r; charge = [];
  }
  function explode(now) {
    phase = "explode"; phaseStart = now; charge = [];
    boom = { x, y, r, start: now };
    sparkW = Math.max(1.5, r * 0.05);
    const nSparks = giant ? 220 : 100;
    for (let i = 0; i < nSparks; i++) {
      const a = Math.random() * 6.283;
      const sp = r * rand(2, giant ? 6 : 7);
      sparks.push({
        x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, age: 0, life: rand(0.6, 1.3),
        hue: rand(190, 290)
      });
    }
    rays = [];
    const nRays = giant ? 28 : 14;
    for (let i = 0; i < nRays; i++) {
      rays.push({ a: (i / nRays) * 6.283 + rand(-0.15, 0.15), len: r * rand(giant ? 2.2 : 2.5, giant ? 4.5 : 5), hue: rand(195, 285) });
    }
    if (opts.onBoom) opts.onBoom();
  }

  function drawBody(now, p) {
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const pulse = 1 + 0.06 * Math.sin(now / 55);
    drawSprite(blue, x, y, r * 3.0 * pulse, 0.55 + 0.35 * p);
    drawSprite(blue, x, y, r * 1.7 * pulse, 0.9);
    drawSprite(white, x, y, r * 0.9, 1);

    const w = Math.max(1.5, r * 0.03);
    // tia điện từ lõi ra mặt cầu, xoay quanh
    const nArcs = (giant ? 10 : 5) + Math.floor(p * 4);
    for (let i = 0; i < nArcs; i++) {
      const a = (now / 400) * (i % 2 ? 1 : -1) + (i * 6.283) / nArcs;
      const aa = a + rand(-0.4, 0.4);
      strokeBolt(boltPoints(x + Math.cos(a) * r * 0.2, y + Math.sin(a) * r * 0.2,
        x + Math.cos(aa) * r * 1.0, y + Math.sin(aa) * r * 1.0, 7, r * 0.12), rand(200, 280), w, 0.9);
    }
    // tia điện bò quanh mặt cầu
    for (let i = 0; i < 3; i++) {
      const a0 = Math.random() * 6.283;
      const pts = [];
      for (let s = 0; s <= 8; s++) {
        const a = a0 + s * 0.09;
        const rad = r * (0.98 + rand(-0.06, 0.06));
        pts.push({ x: x + Math.cos(a) * rad, y: y + Math.sin(a) * rad });
      }
      strokeBolt(pts, rand(200, 260), w, 0.85);
    }
    // tia dài bắn ra ngoài
    if (Math.random() < (phase === "hold" || giant ? 0.6 : 0.3)) {
      const a = Math.random() * 6.283;
      const len = r * rand(0.4, 1.1);
      strokeBolt(boltPoints(x + Math.cos(a) * r, y + Math.sin(a) * r,
        x + Math.cos(a) * (r + len), y + Math.sin(a) * (r + len), 6, len * 0.15), rand(200, 280), w, 0.9);
    }
    // hạt năng lượng bị hút vào
    for (const c of charge) {
      drawSprite(white, x + Math.cos(c.a) * c.d, y + Math.sin(c.a) * c.d, c.s, 0.9);
    }
    ctx.restore();
  }

  function drawBlast(now, dt) {
    if (!boom && !sparks.length) return;
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    if (boom) {
      const bt = (now - boom.start) / 1000;
      if (bt > (giant ? 1.2 : 0.8)) {
        boom = null;
      } else {
        const flashT = giant ? 0.5 : 0.22;
        if (bt < flashT) {
          ctx.globalAlpha = (giant ? 0.8 : 0.4) * (1 - bt / flashT);
          ctx.fillStyle = "rgb(210,225,255)";
          ctx.fillRect(0, 0, canvas.width, canvas.height);
        }
        if (bt < 0.3) drawSprite(white, boom.x, boom.y, boom.r * (1.5 + bt * 10), 1 - bt / 0.3);
        const ringT = giant ? 0.9 : 0.6;
        if (bt < ringT) {
          const p = bt / ringT;
          const reach = giant ? Math.hypot(canvas.width, canvas.height) * 0.6 : boom.r * 4.2;
          ctx.globalAlpha = 1 - p;
          ctx.strokeStyle = "rgb(170,200,255)";
          ctx.lineWidth = Math.max(2, boom.r * 0.15 * (1 - p));
          ctx.beginPath();
          ctx.arc(boom.x, boom.y, boom.r + reach * easeOutCubic(p), 0, 6.283);
          ctx.stroke();
        }
        if (bt < 0.5) {
          for (const ray of rays) {
            const ex = boom.x + Math.cos(ray.a) * ray.len;
            const ey = boom.y + Math.sin(ray.a) * ray.len;
            strokeBolt(boltPoints(boom.x, boom.y, ex, ey, 9, ray.len * 0.05), ray.hue, Math.max(2, boom.r * 0.05), 1 - bt / 0.5);
          }
        }
      }
    }
    if (sparks.length) {
      sparks = sparks.filter((s) => s.age < s.life);
      const drag = Math.pow(0.15, dt);
      for (const s of sparks) {
        s.age += dt;
        s.vx *= drag; s.vy *= drag;
        s.x += s.vx * dt; s.y += s.vy * dt;
        strokeBolt([{ x: s.x - s.vx * 0.04, y: s.y - s.vy * 0.04 }, { x: s.x, y: s.y }], s.hue, sparkW, Math.max(0, 1 - s.age / s.life));
      }
    }
    ctx.restore();
  }

  return {
    get phase() { return phase; },
    get isLive() { return phase === "grow" || phase === "hold"; },

    setHand(info) { if (info) hand = info; },
    begin(now) {
      if (phase === "grow" || phase === "hold") return;
      startGrow(now);
    },
    // dùng cho cầu điện nhỏ: giữ 1 ngón thì tụ cầu liên tục
    setWanted(on, now) {
      wanted = on;
      if (on && phase === "off") startGrow(now);
      else if (!on && (phase === "grow" || phase === "rest")) {
        if (phase === "grow") startFade(now); else phase = "off";
      }
    },
    release(now) { if (phase === "grow" || phase === "hold") explode(now); },
    cancel(now) { if (phase === "grow" || phase === "hold") startFade(now); },
    reset() { phase = "off"; wanted = false; hand = null; charge = []; sparks = []; boom = null; rays = []; },

    draw(now, dt) {
      const t = (now - phaseStart) / 1000;
      if (phase === "grow") {
        const p = clamp(t / growTime, 0, 1);
        r = rMax * (0.08 + 0.92 * easeInOut(p));
        follow(r);
        chargeAcc += (giant ? 120 : 60) * dt;
        while (chargeAcc >= 1) {
          chargeAcc--;
          charge.push({ a: Math.random() * 6.283, d: r * rand(2, 3.2) + rMax * 0.3, spin: rand(-3, 3), s: r * rand(0.05, 0.1) });
        }
        for (const c of charge) {
          c.d -= (c.d * 3 + rMax * 0.8) * dt;
          c.a += c.spin * dt;
        }
        charge = charge.filter((c) => c.d > r * 0.6);
        drawBody(now, p);
        if (p >= 1) {
          if (autoExplode) explode(now);
          else { phase = "hold"; phaseStart = now; charge = []; }
        }
      } else if (phase === "hold") {
        r = rMax * (1 + 0.03 * Math.sin(now / 90));
        follow(r);
        drawBody(now, 1);
      } else if (phase === "fade") {
        const p = clamp(t / FADE_TIME, 0, 1);
        r = fadeFrom * (1 - p);
        follow(r);
        drawBody(now, 0.5);
        if (p >= 1) phase = "off";
      } else if (phase === "explode") {
        if (t >= EXPLODE_TIME) {
          phase = loop && wanted ? "rest" : "off";
          phaseStart = now;
        }
      } else if (phase === "rest") {
        if (!wanted) phase = "off";
        else if (t >= REST_TIME) startGrow(now);
      }
      drawBlast(now, dt);
    }
  };
}

/* ===================== 4d) CHỮ BẰNG ĐIỆN (2 ngón) ===================== */
function createElectricText() {
  const FONT = '-apple-system, "Helvetica Neue", Arial, sans-serif';
  const text = WRITE_TEXT.normalize("NFC");
  const spark = makeGlowSprite(64, [
    [0, "rgba(255,255,255,1)"], [0.35, "rgba(150,200,255,0.8)"], [1, "rgba(60,100,255,0)"]
  ]);

  let active = false, start = 0, alpha = 0, layout = null, layoutKey = "";

  // Vẽ chữ vào một canvas phụ rồi lấy các điểm nằm trên nét chữ để tia điện chạy giữa chúng
  function computeLayout() {
    const W = canvas.width;
    const meas = document.createElement("canvas");
    const mctx = meas.getContext("2d");
    let fs = W * 0.3;
    mctx.font = `bold ${fs}px ${FONT}`;
    let w = mctx.measureText(text).width;
    if (w > W * 0.88) {
      fs *= (W * 0.88) / w;
      mctx.font = `bold ${fs}px ${FONT}`;
      w = mctx.measureText(text).width;
    }
    const cw = Math.max(2, Math.ceil(w + fs * 0.4));
    const ch = Math.max(2, Math.ceil(fs * 1.5));
    meas.width = cw;
    meas.height = ch;
    mctx.font = `bold ${fs}px ${FONT}`;
    mctx.textBaseline = "middle";
    mctx.fillStyle = "#fff";
    mctx.fillText(text, fs * 0.2, ch / 2);

    const step = Math.max(4, Math.round(fs / 26));
    const pts = [];
    try {
      const data = mctx.getImageData(0, 0, cw, ch).data;
      for (let yy = 0; yy < ch; yy += step) {
        for (let xx = 0; xx < cw; xx += step) {
          if (data[(yy * cw + xx) * 4 + 3] > 128) pts.push({ x: xx - fs * 0.2, y: yy - ch / 2 });
        }
      }
    } catch (e) {
      console.warn("Không đọc được nét chữ:", e);
    }
    pts.sort((a, b) => a.x - b.x);
    layout = { fs, w, pts, step };
    layoutKey = W + "x" + canvas.height;
  }

  // đếm số điểm có x <= limit (danh sách đã sắp xếp theo x)
  function countUpTo(pts, limit) {
    let lo = 0, hi = pts.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (pts[mid].x <= limit) lo = mid + 1; else hi = mid;
    }
    return lo;
  }

  return {
    setActive(on, now) {
      if (on && !active) { active = true; start = now; }
      else if (!on && active) { active = false; }
    },
    reset() { active = false; alpha = 0; },

    draw(now, dt) {
      alpha = lerp(alpha, active ? 1 : 0, Math.min(1, dt * (active ? 12 : 6)));
      if (alpha < 0.01) return;
      if (!layout || layoutKey !== canvas.width + "x" + canvas.height) computeLayout();

      const { fs, w, pts, step } = layout;
      const t = (now - start) / 1000;
      const reveal = clamp(t / ELECTRIC.WRITE_SECONDS, 0, 1);
      const limit = reveal * w;
      const n = countUpTo(pts, limit);
      const left = (canvas.width - w) / 2;
      const cy = canvas.height * 0.4;

      drawUnmirrored(() => {
        // nét chữ mờ nền (chỉ phần đã được "viết")
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.beginPath();
        ctx.rect(left - fs * 0.2, cy - fs, limit + fs * 0.2, fs * 2);
        ctx.clip();
        ctx.font = `bold ${fs}px ${FONT}`;
        ctx.textBaseline = "middle";
        ctx.textAlign = "left";
        ctx.shadowColor = "#4aa3ff";
        ctx.shadowBlur = fs * 0.2;
        ctx.fillStyle = "rgba(120,190,255,0.28)";
        ctx.fillText(text, left, cy);
        ctx.restore();

        // tia điện chạy trong nét chữ
        ctx.save();
        ctx.globalCompositeOperation = "lighter";
        const lw = Math.max(1, fs * 0.012);
        if (n > 2) {
          const bolts = Math.min(60, 20 + Math.floor(n / 12));
          for (let i = 0; i < bolts; i++) {
            const A = pts[Math.floor(Math.random() * n)];
            for (let tries = 0; tries < 4; tries++) {
              const B = pts[Math.floor(Math.random() * n)];
              const d = Math.hypot(A.x - B.x, A.y - B.y);
              if (d > step && d < fs * 0.45) {
                strokeBolt(boltPoints(left + A.x, cy + A.y, left + B.x, cy + B.y, 4, d * 0.18),
                  Math.random() < 0.8 ? rand(190, 215) : rand(250, 285), lw, alpha * 0.9);
                break;
              }
            }
          }
        }
        // đầu "bút điện" ở mép chữ đang được viết
        if (reveal < 1 && n > 0) {
          const F = pts[Math.max(0, n - 1 - Math.floor(rand(0, 6)))];
          const fx = left + F.x, fy = cy + F.y;
          drawSprite(spark, fx, fy, fs * 0.6, alpha * 0.9);
          for (let i = 0; i < 3; i++) {
            const a = Math.random() * 6.283, len = fs * rand(0.4, 1.0);
            strokeBolt(boltPoints(fx, fy, fx + Math.cos(a) * len, fy + Math.sin(a) * len, 5, len * 0.15), rand(190, 230), lw * 1.2, alpha);
          }
        }
        ctx.restore();
      });
    }
  };
}

/* ===================== 5) CAMERA + AI + VÒNG LẶP CHÍNH ===================== */
let stream = null;
let handLandmarker = null;
let modelError = false;
let running = false;
let rafId = null;
let lastVideoTime = -1;
let lastRender = performance.now();
let lastMsg = "";
let giantSlot = 0;

// 2 "ô" tay: ô 0 = tay bên TRÁI màn hình, ô 1 = tay bên PHẢI màn hình
function makeSlot() {
  return {
    tracker: createGestureTracker(),
    info: null,
    landmarks: null,
    lastX: null,
    fx: createHandElectric(),
    orb: createElectricOrb({ growTime: ELECTRIC.SMALL_ORB_TIME, autoExplode: true, loop: true, giant: false })
  };
}
const slots = [makeSlot(), makeSlot()];
const duo = createDuo();
const writer = createElectricText();
const giant = createElectricOrb({
  growTime: ELECTRIC.GIANT_ORB_TIME, autoExplode: false, loop: false, giant: true,
  onBoom: () => {
    stageEl.classList.add("shake");
    setTimeout(() => stageEl.classList.remove("shake"), 600);
  }
});
const drawingUtils = new DrawingUtils(ctx);

function setStatus(kind, text) {
  statusEl.className = "badge " + kind;
  statusEl.textContent = text;
}
function setMessage(text) {
  messageEl.textContent = text;
  lastMsg = text;
}

function stateMessage() {
  const st = slots.map((s) => s.tracker.stable);
  let msg;
  if (giant.isLive) {
    msg = giant.phase === "hold"
      ? "Quả cầu điện khổng lồ đã sẵn sàng! Nắm tay để phát nổ, giơ 4 ngón lần nữa để tắt."
      : "Quả cầu điện khổng lồ đang tụ lại...";
  } else if (st[0] === "five" && st[1] === "five") {
    msg = "10 ngón! Điện bùng lên. Đưa hai bàn tay lại gần nhau.";
  } else if (st.includes("one")) msg = "Quả cầu điện đang to dần rồi sẽ nổ...";
  else if (st.includes("two")) msg = "Điện đang viết chữ...";
  else if (st.includes("three")) msg = "Điện đang đổi màu!";
  else if (st.includes("five")) msg = "Điện đang lan ra khắp bàn tay...";
  else if (st.includes("four")) msg = "4 ngón: quả cầu điện khổng lồ.";
  else msg = "Giơ 1 đến 5 ngón tay, hoặc cả hai tay (10 ngón).";
  if (msg !== lastMsg) setMessage(msg);
}

/* ---------- Tải mô hình AI ---------- */
async function loadModel() {
  setStatus("loading", "Đang tải mô hình AI...");
  try {
    const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
    const makeOptions = (delegate) => ({
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      runningMode: "VIDEO",
      numHands: 2 // quét cả hai tay
    });
    try {
      handLandmarker = await HandLandmarker.createFromOptions(fileset, makeOptions("GPU"));
    } catch (gpuErr) {
      console.warn("GPU lỗi, chuyển sang CPU:", gpuErr);
      handLandmarker = await HandLandmarker.createFromOptions(fileset, makeOptions("CPU"));
    }
    if (stream) beginDetection();
    else setStatus("waiting", "Mô hình AI đã sẵn sàng");
  } catch (err) {
    console.error(err);
    modelError = true;
    setStatus("error", "Lỗi camera hoặc mô hình");
    setMessage("Không tải được mô hình AI. Kiểm tra mạng rồi tải lại trang. Camera vẫn có thể bật bình thường.");
  }
}

/* ---------- Camera ---------- */
async function startCamera() {
  if (!window.isSecureContext) {
    setStatus("error", "Lỗi camera hoặc mô hình");
    setMessage("Trang cần chạy qua HTTPS để dùng camera.");
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("error", "Lỗi camera hoặc mô hình");
    setMessage("Trình duyệt này không hỗ trợ camera. Hãy mở bằng Safari.");
    return;
  }
  try {
    setMessage("Đang xin quyền camera...");
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user" },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
    startBtn.hidden = true;
    stopBtn.hidden = false;
    stateMessage();
    if (handLandmarker) beginDetection();
    else if (!modelError) setStatus("loading", "Đang tải mô hình AI...");
  } catch (err) {
    setStatus("error", "Lỗi camera hoặc mô hình");
    if (err.name === "NotAllowedError") {
      setMessage("Bạn đã từ chối quyền camera. Vào Cài đặt > Apps > Safari > Camera, chọn Hỏi hoặc Cho phép, rồi tải lại trang.");
    } else if (err.name === "NotFoundError") {
      setMessage("Không tìm thấy camera.");
    } else if (err.name === "NotReadableError") {
      setMessage("Camera đang được ứng dụng khác sử dụng.");
    } else {
      setMessage("Lỗi camera: " + err.name);
    }
  }
}

function resetEffects() {
  slots.forEach((s) => {
    s.tracker.reset();
    s.info = null;
    s.landmarks = null;
    s.lastX = null;
    s.fx.reset();
    s.orb.reset();
  });
  duo.reset();
  writer.reset();
  giant.reset();
}

function stopCamera() {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  resetEffects();
  handEl.textContent = "Tay: --";
  gestureEl.textContent = "Cử chỉ: --";
  startBtn.hidden = false;
  stopBtn.hidden = true;
  setMessage("Đã tắt camera.");
  if (modelError) setStatus("error", "Lỗi camera hoặc mô hình");
  else if (handLandmarker) setStatus("waiting", "Mô hình AI đã sẵn sàng");
}

/* ---------- Vòng lặp ---------- */
function beginDetection() {
  if (running) return;
  running = true;
  lastVideoTime = -1;
  lastRender = performance.now();
  setStatus("waiting", "Đang chờ bàn tay");
  stateMessage();
  rafId = requestAnimationFrame(loop);
}

function loop(now) {
  if (!running) return;
  if (video.readyState >= 2 && video.videoWidth > 0) {
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }
    if (video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      try {
        handleResult(handLandmarker.detectForVideo(video, performance.now()), now);
      } catch (err) {
        console.error(err);
        running = false;
        setStatus("error", "Lỗi camera hoặc mô hình");
        setMessage("Lỗi khi nhận diện bàn tay. Hãy tải lại trang.");
        return;
      }
    }
    render(now);
  }
  rafId = requestAnimationFrame(loop);
}

// Chia các bàn tay tìm thấy vào 2 ô: ô 0 = bên trái màn hình, ô 1 = bên phải màn hình
function assignHands(list) {
  const out = [null, null];
  if (list.length >= 2) {
    // canvas bị lật gương: x lớn hơn = nằm bên trái màn hình
    list.sort((a, b) => b.info.center.x - a.info.center.x);
    out[0] = list[0];
    out[1] = list[1];
  } else if (list.length === 1) {
    const h = list[0];
    const cx = h.info.center.x;
    let best = -1, bd = Infinity;
    slots.forEach((s, i) => {
      if (s.lastX !== null) {
        const d = Math.abs(cx - s.lastX);
        if (d < bd) { bd = d; best = i; }
      }
    });
    if (best < 0) best = cx > canvas.width / 2 ? 0 : 1;
    out[best] = h;
  }
  return out;
}

function handleResult(result, now) {
  const list = [];
  (result.landmarks || []).slice(0, 2).forEach((lm, i) => {
    let label = result.handedness?.[i]?.[0]?.categoryName || "";
    if (SWAP_HANDEDNESS) label = label === "Left" ? "Right" : label === "Right" ? "Left" : label;
    list.push({ landmarks: lm, info: analyzeHand(lm), label });
  });
  const assigned = assignHands(list);

  slots.forEach((slot, i) => {
    const h = assigned[i];
    slot.info = h ? h.info : null;
    slot.landmarks = h ? h.landmarks : null;
    if (h) slot.lastX = h.info.center.x;
    const change = slot.tracker.update(h ? h.info.name : null);
    if (!h && slot.tracker.stable === "none") slot.lastX = null;
    if (change.changed) onGestureChange(i, change.stable, now);
  });

  applyEffects(now);
  updateReadout(list);
  stateMessage();
}

// Quả cầu điện khổng lồ: 4 ngón tạo / tắt, nắm tay thì nổ
function onGestureChange(i, stable, now) {
  if (stable === "four") {
    if (giant.isLive) giant.cancel(now);
    else {
      giantSlot = i;
      giant.setHand(slots[i].info);
      giant.begin(now);
    }
  } else if (stable === "fist" && giant.isLive) {
    giant.release(now);
  }
}

function applyEffects(now) {
  const st = slots.map((s) => s.tracker.stable);
  const surge = st[0] === "five" && st[1] === "five";
  duo.setSurge(surge);

  slots.forEach((slot, i) => {
    const s = st[i];
    slot.fx.setMode(s === "five" ? (surge ? "surge" : "blue") : s === "three" ? "rainbow" : "off");
    slot.orb.setHand(slot.info);
    slot.orb.setWanted(s === "one", now);
  });
  writer.setActive(st.includes("two"), now);
  if (slots[giantSlot].info) giant.setHand(slots[giantSlot].info);
}

function updateReadout(list) {
  if (list.length === 0) {
    handEl.textContent = "Tay: --";
    gestureEl.textContent = "Cử chỉ: --";
    setStatus("waiting", "Đang chờ bàn tay");
    return;
  }
  const names = list.map((h) => (h.label === "Left" ? "Trái (Left)" : h.label === "Right" ? "Phải (Right)" : "?"));
  handEl.textContent = "Tay: " + names.join(", ");
  const part = (s) => (s.info ? GESTURE_LABELS[s.info.name] : "--");
  const total = slots.reduce((sum, s) => sum + (s.info ? s.info.fingers : 0), 0);
  gestureEl.textContent = `Trái | Phải (theo màn hình): ${part(slots[0])} | ${part(slots[1])} — tổng ${total} ngón duỗi`;
  setStatus("detected", list.length === 2 ? "Đã phát hiện 2 bàn tay" : "Đã phát hiện bàn tay");
}

/* ---------- Vẽ ---------- */
function render(now) {
  const dt = Math.min((now - lastRender) / 1000, 0.05);
  lastRender = now;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // khung xương bàn tay (mờ đi khi có hiệu ứng để điện nhìn rõ hơn)
  const anyEffect = slots.some((s) => s.tracker.stable !== "none" && s.tracker.stable !== "other" && s.tracker.stable !== "fist");
  slots.forEach((slot) => {
    if (!slot.landmarks) return;
    ctx.save();
    ctx.globalAlpha = anyEffect ? 0.45 : 1;
    drawingUtils.drawConnectors(slot.landmarks, HandLandmarker.HAND_CONNECTIONS, { color: "#00e676", lineWidth: 4 });
    drawingUtils.drawLandmarks(slot.landmarks, { color: "#ff1744", lineWidth: 2, radius: 4 });
    ctx.restore();
  });

  slots.forEach((slot) => {
    slot.fx.draw(now, dt, slot.info);
    slot.orb.draw(now, dt);
  });
  duo.draw(now, dt, slots[0].info, slots[1].info);
  writer.draw(now, dt);
  giant.draw(now, dt);
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);
loadModel();
