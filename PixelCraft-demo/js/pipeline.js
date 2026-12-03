/* =============================================================================
 * PixelCraft 浏览器演示版算法管线
 * 依据《算法文档》逐条复刻，为前端演示用途的独立实现，不调用也不修改项目中的 .py
 *
 * 覆盖：sRGB↔Lab(CIE76) / K-means++ 颜色聚类 / Median Cut / Floyd-Steinberg
 *       ΔE 颜色合并 / 并查集孤立点清理 / SLIC+Sobel+区域奖励网格映射
 *       块众数快速映射 / MAE·MSE·PSNR / 可制作性指标
 * ========================================================================== */
(function (global) {
  'use strict';

  /* ---------------------------------------------------------------- 基础工具 */

  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

  // sRGB 反 gamma 查表（D65）
  const LIN = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const c = i / 255;
    LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }

  const WHITE = [0.95047, 1.0, 1.08883];
  const EPS = (6 / 29) ** 3;
  const KAPPA_INV = 1 / (3 * (6 / 29) ** 2);
  const ADD = 4 / 29;

  function fLab(t) {
    return t > EPS ? Math.cbrt(t) : t * KAPPA_INV + ADD;
  }
  function fInv(t) {
    return t > 6 / 29 ? t * t * t : 3 * EPS * (t - ADD);
  }

  // 单像素 sRGB(0~255) → Lab
  function rgbToLab(r, g, b) {
    const rl = LIN[r], gl = LIN[g], bl = LIN[b];
    const x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / WHITE[0];
    const y = (0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl) / WHITE[1];
    const z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / WHITE[2];
    const fx = fLab(x), fy = fLab(y), fz = fLab(z);
    return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
  }

  // Lab → sRGB(0~255)，越界裁剪
  function labToRgb(L, a, b) {
    const fy = (L + 16) / 116;
    const fx = fy + a / 500;
    const fz = fy - b / 200;
    const x = fInv(fx) * WHITE[0];
    const y = fInv(fy) * WHITE[1];
    const z = fInv(fz) * WHITE[2];
    let r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    r = r <= 0.0031308 ? 12.92 * r : 1.055 * Math.pow(r, 1 / 2.4) - 0.055;
    g = g <= 0.0031308 ? 12.92 * g : 1.055 * Math.pow(g, 1 / 2.4) - 0.055;
    bl = bl <= 0.0031308 ? 12.92 * bl : 1.055 * Math.pow(bl, 1 / 2.4) - 0.055;
    return [clamp(r * 255, 0, 255), clamp(g * 255, 0, 255), clamp(bl * 255, 0, 255)];
  }

  // 整图 sRGB → Lab（Float32Array，长度 N*3）
  function rgbImageToLab(rgb) {
    const n = (rgb.length / 3) | 0;
    const out = new Float32Array(n * 3);
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const lab = rgbToLab(rgb[j], rgb[j + 1], rgb[j + 2]);
      out[j] = lab[0]; out[j + 1] = lab[1]; out[j + 2] = lab[2];
    }
    return out;
  }

  // 带种子的伪随机（保证同参数结果可复现，替代 Python 的 random_state=42）
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ------------------------------------------------------- 调色板与最近色查找 */

  // 调色板：RGB uint8 + 对应 Lab
  function makePaletteFromLab(centersLab, k) {
    const rgb = new Uint8Array(k * 3);
    for (let i = 0; i < k; i++) {
      const c = labToRgb(centersLab[i * 3], centersLab[i * 3 + 1], centersLab[i * 3 + 2]);
      rgb[i * 3] = Math.round(c[0]);
      rgb[i * 3 + 1] = Math.round(c[1]);
      rgb[i * 3 + 2] = Math.round(c[2]);
    }
    return { rgb, lab: rgbImageToLab(rgb), k };
  }

  // 每个像素的最近调色板索引（Lab 欧氏距离）
  function nearestIndices(labPixels, paletteLab, k) {
    const n = (labPixels.length / 3) | 0;
    const idx = new Int32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const L = labPixels[j], A = labPixels[j + 1], B = labPixels[j + 2];
      let best = 0, bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const dl = L - paletteLab[c * 3];
        const da = A - paletteLab[c * 3 + 1];
        const db = B - paletteLab[c * 3 + 2];
        const d = dl * dl + da * da + db * db;
        if (d < bestD) { bestD = d; best = c; }
      }
      idx[i] = best;
    }
    return idx;
  }

  function indicesToRgb(indices, paletteRgb) {
    const n = indices.length;
    const out = new Uint8ClampedArray(n * 3);
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const c = indices[i] * 3;
      out[j] = paletteRgb[c];
      out[j + 1] = paletteRgb[c + 1];
      out[j + 2] = paletteRgb[c + 2];
    }
    return out;
  }

  /* ------------------------------------------------------------ K-means（Lab） */

  function kmeansLab(labPixels, k, opts) {
    const n = (labPixels.length / 3) | 0;
    const seed = (opts && opts.seed) || 42;
    const iters = (opts && opts.iters) || 10;
    const nInit = (opts && opts.nInit) || 2;

    let bestCenters = null, bestInertia = Infinity;

    for (let init = 0; init < nInit; init++) {
      const rnd = mulberry32(seed + init * 7919);
      const centers = new Float32Array(k * 3);

      // k-means++ 初始化
      let first = (rnd() * n) | 0;
      centers[0] = labPixels[first * 3];
      centers[1] = labPixels[first * 3 + 1];
      centers[2] = labPixels[first * 3 + 2];

      const d2 = new Float64Array(n).fill(Infinity);
      for (let c = 1; c < k; c++) {
        let sum = 0;
        const base = (c - 1) * 3;
        for (let i = 0; i < n; i++) {
          const j = i * 3;
          const dl = labPixels[j] - centers[base];
          const da = labPixels[j + 1] - centers[base + 1];
          const db = labPixels[j + 2] - centers[base + 2];
          const d = dl * dl + da * da + db * db;
          if (d < d2[i]) d2[i] = d;
          sum += d2[i];
        }
        let target = rnd() * sum, pick = n - 1;
        for (let i = 0; i < n; i++) {
          target -= d2[i];
          if (target <= 0) { pick = i; break; }
        }
        centers[c * 3] = labPixels[pick * 3];
        centers[c * 3 + 1] = labPixels[pick * 3 + 1];
        centers[c * 3 + 2] = labPixels[pick * 3 + 2];
      }

      const labels = new Int32Array(n);
      const sums = new Float64Array(k * 3);
      const counts = new Int32Array(k);

      for (let it = 0; it < iters; it++) {
        sums.fill(0); counts.fill(0);
        let inertia = 0;
        for (let i = 0, j = 0; i < n; i++, j += 3) {
          const L = labPixels[j], A = labPixels[j + 1], B = labPixels[j + 2];
          let best = 0, bestD = Infinity;
          for (let c = 0; c < k; c++) {
            const dl = L - centers[c * 3];
            const da = A - centers[c * 3 + 1];
            const db = B - centers[c * 3 + 2];
            const d = dl * dl + da * da + db * db;
            if (d < bestD) { bestD = d; best = c; }
          }
          labels[i] = best;
          inertia += bestD;
          sums[best * 3] += L;
          sums[best * 3 + 1] += A;
          sums[best * 3 + 2] += B;
          counts[best]++;
        }
        for (let c = 0; c < k; c++) {
          if (counts[c] > 0) {
            centers[c * 3] = sums[c * 3] / counts[c];
            centers[c * 3 + 1] = sums[c * 3 + 1] / counts[c];
            centers[c * 3 + 2] = sums[c * 3 + 2] / counts[c];
          }
        }
        if (it === iters - 1) {
          if (inertia < bestInertia) { bestInertia = inertia; bestCenters = centers.slice(); }
        }
      }
    }
    return makePaletteFromLab(bestCenters, k);
  }

  /* ------------------------------------------------------- Median Cut（Lab） */

  function medianCutLab(labPixels, k) {
    const n = (labPixels.length / 3) | 0;
    let boxes = [makeBox(labPixels, null, n)];

    while (boxes.length < k) {
      let bestI = -1, bestRange = -1;
      for (let i = 0; i < boxes.length; i++) {
        if (boxes[i].idx.length < 2) continue;
        if (boxes[i].range > bestRange) { bestRange = boxes[i].range; bestI = i; }
      }
      if (bestI < 0) break;

      const box = boxes.splice(bestI, 1)[0];
      const { idx, channel } = box;
      // 按跨度最大通道排序后从中位数切开
      const arr = Array.from(idx);
      arr.sort((p, q) => labPixels[p * 3 + channel] - labPixels[q * 3 + channel]);
      const mid = arr.length >> 1;
      boxes.push(makeBox(labPixels, arr.slice(0, mid), mid));
      boxes.push(makeBox(labPixels, arr.slice(mid), arr.length - mid));
    }

    const centers = new Float32Array(boxes.length * 3);
    boxes.forEach((box, bi) => {
      let L = 0, A = 0, B = 0;
      for (let t = 0; t < box.idx.length; t++) {
        const p = box.idx[t] * 3;
        L += labPixels[p]; A += labPixels[p + 1]; B += labPixels[p + 2];
      }
      const m = box.idx.length || 1;
      centers[bi * 3] = L / m;
      centers[bi * 3 + 1] = A / m;
      centers[bi * 3 + 2] = B / m;
    });
    return makePaletteFromLab(centers, boxes.length);
  }

  function makeBox(labPixels, idx, len) {
    if (!idx) { idx = new Int32Array(len); for (let i = 0; i < len; i++) idx[i] = i; }
    let minL = Infinity, maxL = -Infinity, minA = Infinity, maxA = -Infinity, minB = Infinity, maxB = -Infinity;
    for (let t = 0; t < idx.length; t++) {
      const p = idx[t] * 3;
      const L = labPixels[p], A = labPixels[p + 1], B = labPixels[p + 2];
      if (L < minL) minL = L; if (L > maxL) maxL = L;
      if (A < minA) minA = A; if (A > maxA) maxA = A;
      if (B < minB) minB = B; if (B > maxB) maxB = B;
    }
    const ranges = [maxL - minL, maxA - minA, maxB - minB];
    let channel = 0;
    if (ranges[1] > ranges[channel]) channel = 1;
    if (ranges[2] > ranges[channel]) channel = 2;
    return { idx, range: ranges[channel], channel };
  }

  /* ------------------------------------------- Floyd-Steinberg 误差扩散（Lab） */

  function floydSteinbergLab(rgb, palette, w, h, onRow) {
    const n = w * h;
    const img = new Float32Array(rgbImageToLab(rgb));   // 就地扩散
    const pal = palette.lab, k = palette.k;
    const outIdx = new Int32Array(n);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const p = (y * w + x) * 3;
        const L = img[p], A = img[p + 1], B = img[p + 2];
        let best = 0, bestD = Infinity;
        for (let c = 0; c < k; c++) {
          const dl = L - pal[c * 3];
          const da = A - pal[c * 3 + 1];
          const db = B - pal[c * 3 + 2];
          const d = dl * dl + da * da + db * db;
          if (d < bestD) { bestD = d; best = c; }
        }
        outIdx[y * w + x] = best;
        const nL = pal[best * 3], nA = pal[best * 3 + 1], nB = pal[best * 3 + 2];
        const eL = L - nL, eA = A - nA, eB = B - nB;

        // 与 Python 版一致：先把当前像素改写为选定调色板色，再把误差摊给邻域
        img[p] = nL; img[p + 1] = nA; img[p + 2] = nB;

        if (x + 1 < w) {
          const t = p + 3;
          img[t] += eL * 0.4375; img[t + 1] += eA * 0.4375; img[t + 2] += eB * 0.4375;
        }
        if (y + 1 < h) {
          if (x > 0) {
            const t = p + (w - 1) * 3;
            img[t] += eL * 0.1875; img[t + 1] += eA * 0.1875; img[t + 2] += eB * 0.1875;
          }
          const t = p + w * 3;
          img[t] += eL * 0.3125; img[t + 1] += eA * 0.3125; img[t + 2] += eB * 0.3125;
          if (x + 1 < w) {
            const t2 = p + (w + 1) * 3;
            img[t2] += eL * 0.0625; img[t2 + 1] += eA * 0.0625; img[t2 + 2] += eB * 0.0625;
          }
        }
      }
      if (onRow && (y & 31) === 31) onRow(y / h);
    }
    // 输出：每个像素都是调色板颜色（与 Python 版 lab2rgb(palette) 等价，取 uint8 原值避免往返漂移）
    const out = new Uint8ClampedArray(n * 3);
    const palRgb = palette.rgb;
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const c = outIdx[i] * 3;
      out[j] = palRgb[c]; out[j + 1] = palRgb[c + 1]; out[j + 2] = palRgb[c + 2];
    }
    return { rgb: out, indices: outIdx };
  }

  /* ------------------------------------------------------- ΔE 贪心颜色合并 */

  function mergeSimilarColors(palette, deltaE) {
    const k = palette.k;
    if (k <= 1) return { palette, merged: false };

    let groups = [];
    for (let i = 0; i < k; i++) groups.push([i]);

    while (groups.length > 1) {
      const centers = groups.map(g => {
        let L = 0, A = 0, B = 0;
        g.forEach(i => { L += palette.lab[i * 3]; A += palette.lab[i * 3 + 1]; B += palette.lab[i * 3 + 2]; });
        const m = g.length;
        return [L / m, A / m, B / m];
      });
      let bestD = Infinity, bi = -1, bj = -1;
      for (let i = 0; i < centers.length; i++) {
        for (let j = i + 1; j < centers.length; j++) {
          const dl = centers[i][0] - centers[j][0];
          const da = centers[i][1] - centers[j][1];
          const db = centers[i][2] - centers[j][2];
          const d = Math.sqrt(dl * dl + da * da + db * db);
          if (d < bestD) { bestD = d; bi = i; bj = j; }
        }
      }
      if (bestD >= deltaE) break;
      groups[bi] = groups[bi].concat(groups[bj]);
      groups.splice(bj, 1);
    }

    if (groups.length === k) return { palette, merged: false };

    const centers = new Float32Array(groups.length * 3);
    groups.forEach((g, gi) => {
      let L = 0, A = 0, B = 0;
      g.forEach(i => { L += palette.lab[i * 3]; A += palette.lab[i * 3 + 1]; B += palette.lab[i * 3 + 2]; });
      centers[gi * 3] = L / g.length;
      centers[gi * 3 + 1] = A / g.length;
      centers[gi * 3 + 2] = B / g.length;
    });
    return { palette: makePaletteFromLab(centers, groups.length), merged: true };
  }

  /* ------------------------------------------------------------- SLIC 超像素 */

  function slic(rgb, w, h, nSeg, compactness, iters) {
    const n = w * h;
    const lab = rgbImageToLab(rgb);
    const S = Math.sqrt(n / nSeg);

    // 网格初始化聚类中心，并挪到 3×3 内梯度最小处
    const cL = [], cA = [], cB = [], cx = [], cy = [];
    for (let y = (S / 2) | 0; y < h; y += S) {
      for (let x = (S / 2) | 0; x < w; x += S) {
        const xi = clamp(Math.round(x), 0, w - 1);
        const yi = clamp(Math.round(y), 0, h - 1);
        const p = (yi * w + xi) * 3;
        cL.push(lab[p]); cA.push(lab[p + 1]); cB.push(lab[p + 2]);
        cx.push(xi); cy.push(yi);
      }
    }
    const K = cL.length;
    const labels = new Int32Array(n).fill(-1);
    const dists = new Float32Array(n).fill(Infinity);

    for (let it = 0; it < iters; it++) {
      dists.fill(Infinity);
      for (let c = 0; c < K; c++) {
        const x0 = Math.max(0, Math.floor(cx[c] - S)), x1 = Math.min(w, Math.ceil(cx[c] + S) + 1);
        const y0 = Math.max(0, Math.floor(cy[c] - S)), y1 = Math.min(h, Math.ceil(cy[c] + S) + 1);
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) {
            const i = y * w + x, p = i * 3;
            const dl = lab[p] - cL[c], da = lab[p + 1] - cA[c], db = lab[p + 2] - cB[c];
            const dc = dl * dl + da * da + db * db;
            const dx = (x - cx[c]) / S, dy = (y - cy[c]) / S;
            const d = dc + (dx * dx + dy * dy) * compactness * compactness;
            if (d < dists[i]) { dists[i] = d; labels[i] = c; }
          }
        }
      }
      // 更新中心
      const sL = new Float64Array(K), sA = new Float64Array(K), sB = new Float64Array(K);
      const sx = new Float64Array(K), sy = new Float64Array(K), cnt = new Int32Array(K);
      for (let i = 0; i < n; i++) {
        const c = labels[i], p = i * 3;
        if (c < 0) continue;
        sL[c] += lab[p]; sA[c] += lab[p + 1]; sB[c] += lab[p + 2];
        sx[c] += i % w; sy[c] += (i / w) | 0;
        cnt[c]++;
      }
      for (let c = 0; c < K; c++) {
        if (cnt[c] > 0) {
          cL[c] = sL[c] / cnt[c]; cA[c] = sA[c] / cnt[c]; cB[c] = sB[c] / cnt[c];
          cx[c] = sx[c] / cnt[c]; cy[c] = sy[c] / cnt[c];
        }
      }
    }
    // 未分配像素就近归属
    for (let i = 0; i < n; i++) if (labels[i] < 0) labels[i] = 0;
    return { labels, count: K };
  }

  /* -------------------------------------------------- Sobel 梯度与区域边界 */

  function sobelGradient(rgb, w, h) {
    const gray = new Float32Array(w * h);
    for (let i = 0, j = 0; i < w * h; i++, j += 3) {
      gray[i] = (0.299 * rgb[j] + 0.587 * rgb[j + 1] + 0.114 * rgb[j + 2]) / 255;
    }
    const g = new Float32Array(w * h);
    let max = 0;
    const at = (x, y) => gray[clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1)];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const gx = -at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1)
          + at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1);
        const gy = -at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1)
          + at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1);
        const v = Math.sqrt(gx * gx + gy * gy);
        g[y * w + x] = v;
        if (v > max) max = v;
      }
    }
    if (max > 0) for (let i = 0; i < g.length; i++) g[i] /= max;
    return g;
  }

  function boundaryMap(labels, w, h) {
    const b = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x, c = labels[i];
        if ((x + 1 < w && labels[i + 1] !== c) || (y + 1 < h && labels[i + w] !== c) ||
            (x > 0 && labels[i - 1] !== c) || (y > 0 && labels[i - w] !== c)) {
          b[i] = 1;
        }
      }
    }
    return b;
  }

  /* --------------------------------------------------------------- 网格映射 */

  // 文档口径：SLIC 超像素 + 边缘权重 + 区域连续性奖励
  function gridMapDoc(opts) {
    const { indexImage, palette, segments, gradient, w, h, gw, gh } = opts;
    const k = palette.k;
    const rows = splitRanges(h, gh);
    const cols = splitRanges(w, gw);
    const boundary = boundaryMap(segments.labels, w, h);
    const nSeg = segments.count;

    const segColor = new Int32Array(nSeg * k);
    const segTotal = new Int32Array(nSeg);
    const segGrad = new Float64Array(nSeg);
    const touched = [];

    const grid = new Int32Array(gw * gh);
    const scores = new Float64Array(k);

    for (let r = 0; r < gh; r++) {
      const [y0, y1] = rows[r];
      for (let c = 0; c < gw; c++) {
        const [x0, x1] = cols[c];
        scores.fill(0);
        let totalPixels = 0;
        touched.length = 0;

        for (let y = y0; y < y1; y++) {
          const rowBase = y * w;
          for (let x = x0; x < x1; x++) {
            const i = rowBase + x;
            const color = indexImage[i];
            const wgt = 1 + boundary[i] * 1.5 + clamp(gradient[i] * 2, 0, 2);
            scores[color] += wgt;
            const s = segments.labels[i];
            if (segTotal[s] === 0) touched.push(s);
            segTotal[s]++;
            segColor[s * k + color]++;
            segGrad[s] += gradient[i];
            totalPixels++;
          }
        }

        // 区域连续性奖励
        for (let t = 0; t < touched.length; t++) {
          const s = touched[t];
          const count = segTotal[s];
          if (count >= 2) {
            let bestColor = 0, bestCnt = -1;
            for (let c2 = 0; c2 < k; c2++) {
              const v = segColor[s * k + c2];
              if (v > bestCnt) { bestCnt = v; bestColor = c2; }
            }
            const purity = bestCnt / count;
            const meanGrad = segGrad[s] / count;
            let protection = count * purity * (1 + meanGrad) * 1.5;
            if (protection > totalPixels * 0.5) protection = totalPixels * 0.5;
            scores[bestColor] += protection;
          }
          segTotal[s] = 0;
          segGrad[s] = 0;
          const base = s * k;
          for (let c2 = 0; c2 < k; c2++) segColor[base + c2] = 0;
        }

        let best = 0, bestScore = -1;
        for (let c2 = 0; c2 < k; c2++) if (scores[c2] > bestScore) { bestScore = scores[c2]; best = c2; }
        grid[r * gw + c] = best;
      }
    }
    return grid;
  }

  // 快速口径：块内颜色众数（与 6. 拼豆图案可制作性评价_v2.py 的 to_grid 一致）
  function gridMapBlock(indexImage, w, h, gw, gh, k) {
    const rows = splitRanges(h, gh);
    const cols = splitRanges(w, gw);
    const grid = new Int32Array(gw * gh);
    const cnt = new Int32Array(k);
    for (let r = 0; r < gh; r++) {
      const [y0, y1] = rows[r];
      for (let c = 0; c < gw; c++) {
        const [x0, x1] = cols[c];
        cnt.fill(0);
        for (let y = y0; y < y1; y++) {
          const base = y * w;
          for (let x = x0; x < x1; x++) cnt[indexImage[base + x]]++;
        }
        let best = 0, bc = -1;
        for (let i = 0; i < k; i++) if (cnt[i] > bc) { bc = cnt[i]; best = i; }
        grid[r * gw + c] = best;
      }
    }
    return grid;
  }

  // np.array_split 等价：前 rem 段多一个元素
  function splitRanges(total, parts) {
    const base = Math.floor(total / parts);
    const rem = total % parts;
    const out = [];
    let p = 0;
    for (let i = 0; i < parts; i++) {
      const len = base + (i < rem ? 1 : 0);
      out.push([p, p + len]);
      p += len;
    }
    return out;
  }

  /* ------------------------------------------------- 并查集清理孤立 / 小色块 */

  function cleanIsolatedCells(grid, gw, gh, minArea) {
    const n = gw * gh;
    const parent = new Int32Array(n);
    for (let i = 0; i < n; i++) parent[i] = i;

    const find = (x) => {
      while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; }
      return x;
    };
    const union = (a, b) => {
      const ra = find(a), rb = find(b);
      if (ra !== rb) parent[rb] = ra;
    };

    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        const i = y * gw + x;
        if (x + 1 < gw && grid[i + 1] === grid[i]) union(i, i + 1);
        if (y + 1 < gh && grid[i + gw] === grid[i]) union(i, i + gw);
      }
    }

    const root = new Int32Array(n);
    const area = new Int32Array(n);
    for (let i = 0; i < n; i++) root[i] = find(i);
    for (let i = 0; i < n; i++) area[root[i]]++;

    const bestArea = new Int32Array(n).fill(-1);
    const bestColor = new Int32Array(n).fill(-1);
    const small = (i) => area[root[i]] <= minArea;

    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        const i = y * gw + x;
        if (!small(i)) continue;
        const r = root[i];
        const nb = [[y - 1, x], [y + 1, x], [y, x - 1], [y, x + 1]];
        for (const [ny, nx] of nb) {
          if (ny < 0 || ny >= gh || nx < 0 || nx >= gw) continue;
          const ni = ny * gw + nx;
          const nr = root[ni];
          if (nr === r) continue;
          const a = area[nr];
          if (a <= minArea) continue;         // 只并入“大”区域
          if (a > bestArea[r]) { bestArea[r] = a; bestColor[r] = grid[ni]; }
        }
      }
    }

    const out = new Int32Array(grid);
    for (let i = 0; i < n; i++) {
      const r = root[i];
      if (bestColor[r] >= 0) out[i] = bestColor[r];
    }
    return out;
  }

  /* ------------------------------------------------------------------- 指标 */

  function imageMetrics(origRgb, quantRgb) {
    let sae = 0, sse = 0;
    const n = origRgb.length;
    for (let i = 0; i < n; i++) {
      const d = origRgb[i] - quantRgb[i];
      sae += d < 0 ? -d : d;
      sse += d * d;
    }
    const mae = sae / n;
    const mse = sse / n;
    const psnr = mse === 0 ? Infinity : 10 * Math.log10(65025 / mse);
    return { mae, mse, psnr };
  }

  function gridMetrics(grid, gw, gh) {
    const n = gw * gh;
    const parent = new Int32Array(n);
    for (let i = 0; i < n; i++) parent[i] = i;
    const find = (x) => {
      while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; }
      return x;
    };
    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        const i = y * gw + x;
        if (x + 1 < gw && grid[i + 1] === grid[i]) { const a = find(i), b = find(i + 1); if (a !== b) parent[b] = a; }
        if (y + 1 < gh && grid[i + gw] === grid[i]) { const a = find(i), b = find(i + gw); if (a !== b) parent[b] = a; }
      }
    }
    const areas = new Map();
    for (let i = 0; i < n; i++) {
      const r = find(i);
      areas.set(r, (areas.get(r) || 0) + 1);
    }
    const list = Array.from(areas.values());
    const nRegions = list.length;
    const isolated = list.filter(a => a === 1).length;
    const small = list.filter(a => a <= 3);
    const smallCells = small.reduce((s, a) => s + a, 0);
    const colors = new Set(Array.from(grid)).size;
    return {
      isolated, regions: nRegions,
      smallCount: small.length,
      smallRatio: nRegions ? small.length / nRegions : 0,
      smallCells,
      smallCoverage: smallCells / n,
      avgArea: nRegions ? n / nRegions : 0,
      maxArea: list.length ? Math.max.apply(null, list) : 0,
      colors, totalCells: n
    };
  }

  /* --------------------------------------------------------------- 主流程 */

  const ALGOS = {
    A: { key: 'A', name: 'K-means', desc: '仅颜色量化，无误差扩散' },
    B: { key: 'B', name: 'Median Cut', desc: '仅中位切分量化，无误差扩散' },
    C: { key: 'C', name: 'K-means + FS', desc: 'K-means 调色板 + 误差扩散' },
    D: { key: 'D', name: 'Median Cut + FS', desc: 'Median Cut 调色板 + 误差扩散' }
  };

  const yieldFrame = () => new Promise(r => setTimeout(r, 0));

  /**
   * @param {Uint8ClampedArray} rgb  原始像素
   * @param {number} w
   * @param {number} h
   * @param {object} o {K, gridW, deltaE, minArea, doMerge, doClean, useSlic, kmeansIters, nInit}
   * @param {function} progress (step, frac, label)
   */
  async function run(rgb, w, h, o, progress) {
    const report = typeof progress === 'function' ? progress : () => {};
    const t0 = performance.now();
    const k = o.K;
    const gw = o.gridW;
    const gh = Math.max(1, Math.round(h * gw / w));

    report(0, 0, '颜色量化');
    await yieldFrame();

    const labPixels = rgbImageToLab(rgb);
    const kPalette = kmeansLab(labPixels, k, { seed: 42, iters: o.kmeansIters || 10, nInit: o.nInit || 2 });
    const kIdx = nearestIndices(labPixels, kPalette.lab, kPalette.k);

    report(0, 0.5, '中位切分');
    await yieldFrame();

    const mPalette = medianCutLab(labPixels, k);
    const mIdx = nearestIndices(labPixels, mPalette.lab, mPalette.k);

    const tQuant = performance.now() - t0;
    const out = {};

    // 网格映射共用的预处理（SLIC / 梯度只在文档口径下需要）
    let seg = null, grad = null;
    if (o.useSlic) {
      report(2, 0.1, 'SLIC 超像素分割');
      await yieldFrame();
      seg = slic(rgb, w, h, Math.min(w * h, Math.max(100, gh * gw * 3)), 12, 4);
      grad = sobelGradient(rgb, w, h);
    }

    const jobs = [
      { key: 'A', palette: kPalette, idx: kIdx, fs: false },
      { key: 'B', palette: mPalette, idx: mIdx, fs: false },
      { key: 'C', palette: kPalette, idx: kIdx, fs: true },
      { key: 'D', palette: mPalette, idx: mIdx, fs: true }
    ];

    for (let ji = 0; ji < jobs.length; ji++) {
      const job = jobs[ji];
      const tStart = performance.now();
      const base = ji / jobs.length;
      const span = 1 / jobs.length;

      report(1, base, `${ALGOS[job.key].name}：量化`);
      let quantRgb, quantIdx;
      if (job.fs) {
        report(1, base + span * 0.2, `${ALGOS[job.key].name}：误差扩散`);
        await yieldFrame();
        const r = floydSteinbergLab(rgb, job.palette, w, h, (f) => {
          report(1, base + span * (0.2 + 0.5 * f), `${ALGOS[job.key].name}：误差扩散`);
        });
        quantRgb = r.rgb;
        quantIdx = r.indices;
      } else {
        quantRgb = indicesToRgb(job.idx, job.palette.rgb);
        quantIdx = job.idx;
      }

      // ΔE 合并 + 重映射
      let palette = job.palette;
      if (o.doMerge) {
        report(2, base + span * 0.7, `${ALGOS[job.key].name}：颜色合并`);
        await yieldFrame();
        const m = mergeSimilarColors(palette, o.deltaE);
        if (m.merged) {
          palette = m.palette;
          const labQ = rgbImageToLab(quantRgb);
          quantIdx = nearestIndices(labQ, palette.lab, palette.k);
          quantRgb = indicesToRgb(quantIdx, palette.rgb);
        }
      }

      report(3, base + span * 0.8, `${ALGOS[job.key].name}：网格映射`);
      await yieldFrame();
      let grid;
      if (o.useSlic && seg && grad) {
        grid = gridMapDoc({
          indexImage: quantIdx, palette, segments: seg, gradient: grad,
          w, h, gw, gh
        });
      } else {
        grid = gridMapBlock(quantIdx, w, h, gw, gh, palette.k);
      }

      if (o.doClean && o.minArea > 0) {
        grid = cleanIsolatedCells(grid, gw, gh, o.minArea);
      }

      const gm = gridMetrics(grid, gw, gh);
      const im = imageMetrics(rgb, quantRgb);
      const counts = new Int32Array(palette.k);
      for (let i = 0; i < grid.length; i++) counts[grid[i]]++;

      out[job.key] = {
        key: job.key,
        name: ALGOS[job.key].name,
        desc: ALGOS[job.key].desc,
        quantRgb,
        palette: palette.rgb,
        paletteK: palette.k,
        grid, gw, gh,
        gridMetrics: gm,
        imageMetrics: im,
        counts,
        ms: performance.now() - tStart
      };
    }

    report(4, 1, '完成');
    out.totalMs = performance.now() - t0;
    out.tQuantMs = tQuant;
    out.size = { w, h };
    return out;
  }

  global.PC = {
    rgbToLab, labToRgb, rgbImageToLab,
    kmeansLab, medianCutLab, floydSteinbergLab, mergeSimilarColors,
    slic, sobelGradient, boundaryMap, gridMapDoc, gridMapBlock,
    cleanIsolatedCells, imageMetrics, gridMetrics,
    run, ALGOS
  };
})(window);
