/* =============================================================================
 * PixelCraft 演示 · 交互与绘制
 * ========================================================================== */
(function () {
  'use strict';

  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  const state = {
    samples: [],
    cur: null,            // {name, img, w, h}
    view: 'grid',
    res: 320,
    opts: {
      K: 16, gridW: 52, deltaE: 5, minArea: 3,
      doMerge: true, doClean: false, useSlic: true
    },
    results: null,
    pendingOpen: null,
    pendingSample: 0,
    token: 0,
    busy: false,
    modalKey: null
  };

  const els = {
    samples: $('#samples'),
    sampleCount: $('#sampleCount'),
    dropzone: $('#dropzone'),
    fileInput: $('#fileInput'),
    steps: $$('#steps li'),
    progressFill: $('#progressFill'),
    progressText: $('#progressText'),
    runCost: $('#runCost'),
    cards: $('#cards'),
    metricsBody: $('#metricsBody'),
    srcInfo: $('#srcInfo'),
    gridInfo: $('#gridInfo'),
    viewTabs: $('#viewTabs'),
    kRange: $('#kRange'), kVal: $('#kVal'),
    deRange: $('#deRange'), deVal: $('#deVal'),
    maRange: $('#maRange'), maVal: $('#maVal'),
    gridSeg: $('#gridSeg'), mapSeg: $('#mapSeg'), resSeg: $('#resSeg'),
    mergeChk: $('#mergeChk'), cleanChk: $('#cleanChk'),
    rerun: $('#rerun'),
    srcView: $('#srcView'),
    imgName: $('#imgName'),
    toast: $('#toast'),
    modal: $('#modal'), modalBody: $('#modalBody'), modalFoot: $('#modalFoot'),
    modalBadge: $('#modalBadge'), modalName: $('#modalName'), modalMeta: $('#modalMeta'),
    modalExport: $('#modalExport'), modalClose: $('#modalClose')
  };

  const FONT = '11px "SF Mono", Menlo, Monaco, "Courier New", monospace';
  const FONT_B = '600 11px "SF Mono", Menlo, Monaco, "Courier New", monospace';
  const rgbStr = (p, i) => `rgb(${p[i * 3]},${p[i * 3 + 1]},${p[i * 3 + 2]})`;

  /* ------------------------------------------------------------ 卡片骨架 */

  function buildCards() {
    const order = ['A', 'B', 'C', 'D'];
    els.cards.innerHTML = order.map(k => `
      <article class="card" data-alg="${k}">
        <div class="card-head">
          <span class="badge">${k}</span>
          <div class="card-title">
            <b>${PC.ALGOS[k].name}</b>
            <small>${PC.ALGOS[k].desc}</small>
          </div>
          <span class="card-ms" data-ms>—</span>
        </div>
        <div class="card-stage">
          <canvas data-canvas></canvas>
          <span class="zoom-hint">点击看图纸</span>
        </div>
        <div class="card-foot" data-foot>
          <span>—</span>
        </div>
      </article>
    `).join('');

    $$('.card').forEach(card => {
      card.addEventListener('click', () => openModal(card.dataset.alg));
    });
  }

  /* -------------------------------------------------------------- 样本区 */

  function buildSamples() {
    const list = (window.DEMO_DATA && window.DEMO_DATA.samples) || [];
    state.samples = list.slice();
    renderSamples();
  }

  function renderSamples() {
    els.samples.innerHTML = state.samples.map((s, i) => `
      <button data-i="${i}" title="${s.name}" class="${state.cur && state.cur.sample === s ? 'on' : ''}">
        <img src="${s.dataUrl}" alt="${s.name}">
        <span class="tag">${s.group || ''}</span>
      </button>
    `).join('');
    els.sampleCount.textContent = `${state.samples.length} 张`;
    $$('#samples button').forEach(btn => {
      btn.addEventListener('click', () => selectSample(+btn.dataset.i));
    });
  }

  function selectSample(i) {
    const s = state.samples[i];
    if (!s) return;
    const img = new Image();
    img.onload = () => {
      state.cur = { name: s.name, img, w: img.naturalWidth, h: img.naturalHeight, sample: s };
      renderSamples();
      scheduleRun(true);
    };
    img.src = s.dataUrl;
  }

  let toastTimer = null;
  function toast(msg) {
    if (!els.toast) return;
    els.toast.textContent = msg;
    els.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { els.toast.hidden = true; }, 2800);
  }

  function loadFile(file) {
    if (!file) return;
    const isImage = /^image\//i.test(file.type || '') || /\.(png|jpe?g|webp|bmp|gif)$/i.test(file.name || '');
    if (!isImage) {
      toast('只支持图片文件（jpg / png / webp / bmp）');
      return;
    }

    els.progressText.textContent = '正在读取图片…';
    const fr = new FileReader();
    fr.onerror = () => toast('文件读取失败，换一张试试');
    fr.onload = () => {
      const img = new Image();
      img.onerror = () => toast('这张图无法解码（HEIC 等格式请先转成 jpg / png）');
      img.onload = () => {
        const name = (file.name || '自定义图片').replace(/\.[^.]+$/, '');
        const item = {
          id: 'custom',
          name,
          group: '自定义',
          dataUrl: fr.result,
          custom: true
        };
        // 自定义图固定占最后一格，重复上传时替换
        state.samples = state.samples.filter(x => !x.custom).concat([item]);
        state.cur = {
          name, img,
          w: img.naturalWidth, h: img.naturalHeight,
          sample: item
        };
        els.imgName.textContent = name;
        renderSamples();
        scheduleRun(true);
      };
      img.src = fr.result;
    };
    fr.readAsDataURL(file);
  }

  /* ---------------------------------------------------------------- 运行 */

  let timer = null;
  function scheduleRun(now) {
    clearTimeout(timer);
    if (now) return run();
    timer = setTimeout(run, 180);
  }

  function workingPixels() {
    const { img } = state.cur;
    const long = Math.max(img.naturalWidth, img.naturalHeight);
    const scale = Math.min(1, state.res / long);
    const w = Math.max(8, Math.round(img.naturalWidth * scale));
    const h = Math.max(8, Math.round(img.naturalHeight * scale));
    const cv = document.createElement('canvas');
    cv.width = w; cv.height = h;
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, w, h);

    // getImageData 是 RGBA 四通道，算法管线只接受 RGB 三通道，这里剥掉 alpha
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const rgb = new Uint8ClampedArray(w * h * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
      rgb[j] = rgba[i];
      rgb[j + 1] = rgba[i + 1];
      rgb[j + 2] = rgba[i + 2];
    }
    return { data: rgb, w, h };
  }

  async function run() {
    if (!state.cur) return;
    const my = ++state.token;
    setBusy(true);

    const { data, w, h } = workingPixels();
    els.imgName.textContent = state.cur.name || '未命名';
    els.srcInfo.textContent = `工作图 ${w}×${h}`;

    try {
      const res = await PC.run(data, w, h, state.opts, (step, frac, label) => {
        if (my !== state.token) return;
        paintProgress(step, frac, label);
      });
      if (my !== state.token) return;
      state.results = res;
      renderAll();
      if (state.autoSrc) { openSource(); state.autoSrc = false; }
      if (state.pendingOpen) {
        const key = state.pendingOpen;
        state.pendingOpen = null;
        openModal(key);
      }
      els.runCost.textContent = `${res.totalMs.toFixed(0)} ms`;
      els.progressFill.style.width = '100%';
      els.progressText.textContent = '完成';
      markSteps(5);
    } catch (e) {
      console.error(e);
      els.progressText.textContent = '计算出错：' + e.message;
    } finally {
      if (my === state.token) setBusy(false);
    }
  }

  function paintProgress(step, frac, label) {
    const overall = Math.min(100, ((step + Math.max(0, Math.min(1, frac))) / 5) * 100);
    els.progressFill.style.width = overall.toFixed(1) + '%';
    els.progressText.textContent = label || '';
    markSteps(step);
  }

  function markSteps(active) {
    els.steps.forEach(li => {
      const s = +li.dataset.step;
      li.classList.toggle('active', s === active);
      li.classList.toggle('done', active >= 0 ? s < active : false);
    });
  }

  function setBusy(b) {
    state.busy = b;
    els.cards.classList.toggle('busy', b);
  }

  /* -------------------------------------------------------------- 渲染 */

  function renderAll() {
    const res = state.results;
    if (!res) return;
    ['A', 'B', 'C', 'D'].forEach(k => renderCard(k, res[k]));
    renderMetrics(res);
    const r = res.A;
    els.gridInfo.textContent = `网格 ${r.gw}×${r.gh} · ${r.gridMetrics.totalCells} 格`;
  }

  function stageWidth(card) {
    const stage = card.querySelector('.card-stage');
    const w = stage.clientWidth - 20;
    return Math.max(120, w);
  }

  function renderCard(key, r) {
    const card = document.querySelector(`.card[data-alg="${key}"]`);
    if (!card) return;
    const canvas = card.querySelector('canvas');
    const foot = card.querySelector('[data-foot]');
    const ms = card.querySelector('[data-ms]');

    ms.textContent = `${Math.max(1, Math.round(r.ms))} ms`;
    const g = r.gridMetrics, im = r.imageMetrics;
    foot.innerHTML = `
      <span>颜色 <b>${g.colors}</b></span>
      <span>孤立 <b>${g.isolated}</b></span>
      <span>连通 <b>${g.regions}</b></span>
      <span>小色块 <b>${(g.smallRatio * 100).toFixed(0)}%</b></span>
      <span>PSNR <b>${im.psnr === Infinity ? '∞' : im.psnr.toFixed(1)}</b></span>
    `;

    if (state.view === 'quant') drawQuant(canvas, r, stageWidth(card));
    else drawGrid(canvas, r, stageWidth(card));
  }

  function prepareCanvas(canvas, cssW, cssH) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = cssW + 'px';
    canvas.style.height = cssH + 'px';
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = false;
    return ctx;
  }

  function drawGrid(canvas, r, avail) {
    const maxH = 308;
    const cell = Math.max(2, Math.min(Math.floor(avail / r.gw), Math.floor(maxH / r.gh), 16));
    const w = cell * r.gw, h = cell * r.gh;
    const ctx = prepareCanvas(canvas, w, h);

    ctx.fillStyle = '#fbf9f3';
    ctx.fillRect(0, 0, w, h);

    for (let y = 0; y < r.gh; y++) {
      for (let x = 0; x < r.gw; x++) {
        const idx = r.grid[y * r.gw + x];
        ctx.fillStyle = rgbStr(r.palette, idx);
        ctx.fillRect(x * cell, y * cell, cell, cell);
      }
    }

    if (cell >= 5) {
      ctx.lineWidth = 0.5;
      for (let x = 0; x <= r.gw; x++) {
        ctx.strokeStyle = x % 5 === 0 ? 'rgba(0,0,0,.22)' : 'rgba(0,0,0,.07)';
        ctx.beginPath(); ctx.moveTo(x * cell, 0); ctx.lineTo(x * cell, h); ctx.stroke();
      }
      for (let y = 0; y <= r.gh; y++) {
        ctx.strokeStyle = y % 5 === 0 ? 'rgba(0,0,0,.22)' : 'rgba(0,0,0,.07)';
        ctx.beginPath(); ctx.moveTo(0, y * cell); ctx.lineTo(w, y * cell); ctx.stroke();
      }
    }
  }

  function drawQuant(canvas, r, avail) {
    const { w: ow, h: oh } = state.results.size;
    const off = document.createElement('canvas');
    off.width = ow;
    off.height = oh;
    const octx = off.getContext('2d');
    const imgData = octx.createImageData(ow, oh);
    const dst = imgData.data, src = r.quantRgb;
    for (let i = 0, j = 0; i < dst.length; i += 4, j += 3) {
      dst[i] = src[j];
      dst[i + 1] = src[j + 1];
      dst[i + 2] = src[j + 2];
      dst[i + 3] = 255;          // createImageData 默认 alpha=0，必须显式填充
    }
    octx.putImageData(imgData, 0, 0);

    const scale = Math.min(avail / ow, 308 / oh);
    const w = Math.round(ow * scale);
    const h = Math.round(oh * scale);
    const ctx = prepareCanvas(canvas, w, h);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, w, h);
  }

  /* ------------------------------------------------------------ 指标表 */

  const COLS = [
    { k: 'colors', label: '实际颜色数', fmt: v => v, better: null },
    { k: 'isolated', label: '孤立格子', fmt: v => v, better: 'min' },
    { k: 'regions', label: '连通区域', fmt: v => v, better: 'min' },
    { k: 'smallRatio', label: '小色块比例', fmt: v => (v * 100).toFixed(1) + '%', better: 'min' },
    { k: 'smallCoverage', label: '小色块覆盖率', fmt: v => (v * 100).toFixed(1) + '%', better: 'min' },
    { k: 'avgArea', label: '平均区域面积', fmt: v => v.toFixed(2), better: null },
    { k: 'maxArea', label: '最大区域面积', fmt: v => v, better: 'max' },
    { k: 'totalCells', label: '拼豆总数', fmt: v => v, better: null },
    { k: 'mae', label: 'MAE', fmt: v => v.toFixed(2), better: 'min' },
    { k: 'psnr', label: 'PSNR', fmt: v => (v === Infinity ? '∞' : v.toFixed(2)), better: 'max' },
    { k: 'ms', label: '耗时', fmt: v => Math.max(1, Math.round(v)) + ' ms', better: null }
  ];

  function renderMetrics(res) {
    const rows = ['A', 'B', 'C', 'D'].map(k => {
      const r = res[k], g = r.gridMetrics;
      return {
        key: k, name: r.name,
        values: {
          colors: g.colors, isolated: g.isolated, regions: g.regions,
          smallRatio: g.smallRatio, smallCoverage: g.smallCoverage,
          avgArea: g.avgArea, maxArea: g.maxArea, totalCells: g.totalCells,
          mae: r.imageMetrics.mae, psnr: r.imageMetrics.psnr, ms: r.ms
        }
      };
    });

    const best = {};
    COLS.forEach(c => {
      if (!c.better) return;
      const vals = rows.map(r => r.values[c.k]);
      best[c.k] = c.better === 'min' ? Math.min.apply(null, vals) : Math.max.apply(null, vals);
    });

    els.metricsBody.innerHTML = rows.map(r => `
      <tr>
        <td class="col-alg alg"><span class="badge" style="width:18px;height:18px;font-size:10px">${r.key}</span>${r.name}</td>
        ${COLS.map(c => {
          const v = r.values[c.k];
          const isBest = c.better && v === best[c.k] && rows.length > 1;
          return `<td class="${isBest ? 'best' : ''}">${c.fmt(v)}</td>`;
        }).join('')}
      </tr>
    `).join('');
  }

  /* ------------------------------------------------------- 图纸（含图例） */

  function drawPattern(r, cell) {
    const g = r.gridMetrics;
    const padL = 46, padT = 60, padB = 34;
    const legendW = 236;
    const rowsPerCol = g.colors > 22 ? Math.ceil(g.colors / 2) : g.colors;
    const legendRowH = 22;
    const legendNeeded = 30 + rowsPerCol * legendRowH + 26;

    const gridW = r.gw * cell, gridH = r.gh * cell;
    const W = padL + gridW + legendW;
    const H = Math.max(padT + gridH + padB, padT + legendNeeded);

    const cv = document.createElement('canvas');
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = W * dpr; cv.height = H * dpr;
    cv.style.width = W + 'px'; cv.style.height = H + 'px';
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#fbf9f3'; ctx.fillRect(0, 0, W, H);
    ctx.textBaseline = 'middle';

    // 标题
    ctx.fillStyle = '#14130e';
    ctx.font = '700 14px "PingFang SC", sans-serif';
    ctx.fillText(`PIXELCRAFT / ${r.key}  ${r.name}`, padL, 18);
    ctx.font = FONT;
    ctx.fillStyle = '#6f6a5b';
    ctx.fillText(`${r.gw} × ${r.gh} 格 · ${g.totalCells} 颗 · ${g.colors} 色 · PSNR ${r.imageMetrics.psnr === Infinity ? '∞' : r.imageMetrics.psnr.toFixed(2)} dB`, padL, 35);

    // 格子
    for (let y = 0; y < r.gh; y++) {
      for (let x = 0; x < r.gw; x++) {
        ctx.fillStyle = rgbStr(r.palette, r.grid[y * r.gw + x]);
        ctx.fillRect(padL + x * cell, padT + y * cell, cell, cell);
      }
    }
    // 网格线
    for (let x = 0; x <= r.gw; x++) {
      ctx.strokeStyle = x % 5 === 0 ? 'rgba(0,0,0,.55)' : 'rgba(0,0,0,.12)';
      ctx.lineWidth = x % 5 === 0 ? 1.4 : 0.6;
      ctx.beginPath(); ctx.moveTo(padL + x * cell, padT); ctx.lineTo(padL + x * cell, padT + gridH); ctx.stroke();
    }
    for (let y = 0; y <= r.gh; y++) {
      ctx.strokeStyle = y % 5 === 0 ? 'rgba(0,0,0,.55)' : 'rgba(0,0,0,.12)';
      ctx.lineWidth = y % 5 === 0 ? 1.4 : 0.6;
      ctx.beginPath(); ctx.moveTo(padL, padT + y * cell); ctx.lineTo(padL + gridW, padT + y * cell); ctx.stroke();
    }

    // 行列坐标
    ctx.fillStyle = '#3d3a2f';
    ctx.font = FONT;
    ctx.textAlign = 'center';
    for (let x = 0; x < r.gw; x += 5) ctx.fillText(String(x + 1), padL + x * cell + cell / 2, padT - 11);
    ctx.textAlign = 'right';
    for (let y = 0; y < r.gh; y += 5) ctx.fillText(String(y + 1), padL - 8, padT + y * cell + cell / 2);
    ctx.textAlign = 'left';

    // 图例
    const lx = padL + gridW + 18;
    const ly = padT + 14;
    ctx.fillStyle = '#6f6a5b';
    ctx.font = FONT_B;
    ctx.textAlign = 'left';
    ctx.fillText('材料清单', lx, ly - 14);

    const items = [];
    for (let i = 0; i < r.paletteK; i++) {
      if (r.counts[i] > 0) items.push({ i, n: r.counts[i] });
    }
    items.sort((a, b) => b.n - a.n);

    const perCol = Math.ceil(items.length / (items.length > 22 ? 2 : 1));
    const colW = (items.length > 22 ? legendW - 20 : legendW) / (items.length > 22 ? 2 : 1);
    items.forEach((it, idx) => {
      const c = Math.floor(idx / perCol), rr = idx % perCol;
      const x = lx + c * colW;
      const y = ly + rr * legendRowH;
      ctx.fillStyle = rgbStr(r.palette, it.i);
      ctx.fillRect(x, y - 7, 14, 14);
      ctx.strokeStyle = 'rgba(0,0,0,.25)';
      ctx.lineWidth = 0.8;
      ctx.strokeRect(x + .5, y - 6.5, 13, 13);
      ctx.fillStyle = '#14130e';
      ctx.font = FONT;
      ctx.fillText(`#${String(it.i).padStart(2, '0')}`, x + 20, y);
      ctx.fillStyle = '#6f6a5b';
      ctx.fillText(`${it.n}`, x + 20 + (items.length > 22 ? 26 : 30), y);
    });

    // 底部合计
    ctx.fillStyle = '#14130e';
    ctx.font = FONT_B;
    const totalY = ly + perCol * legendRowH + 18;
    ctx.fillText(`合计 ${g.totalCells} 颗 · ${g.colors} 色`, lx, totalY);
    ctx.fillStyle = '#6f6a5b';
    ctx.font = FONT;
    ctx.fillText(`孤立格 ${g.isolated} · 连通区域 ${g.regions} · 小色块占比 ${(g.smallRatio * 100).toFixed(1)}%`, padL, H - 16);

    return cv;
  }

  /* ------------------------------------------------------------- 弹层 */

  function openModal(key) {
    const res = state.results;
    if (!res) return;
    const r = res[key];
    state.modalKey = key;

    els.modalExport.style.display = '';
    els.modalBadge.textContent = key;
    els.modalName.textContent = r.name;
    els.modalMeta.textContent = `${r.gw}×${r.gh} 格 · ${r.gridMetrics.colors} 色 · ${r.ms.toFixed(0)} ms`;

    els.modalBody.innerHTML = '';
    const maxW = Math.min(window.innerWidth * 0.84, 1000) - 46 - 236;
    const maxH = window.innerHeight * 0.66 - 52 - 34;
    const cell = Math.max(6, Math.min(16, Math.floor(Math.min(maxW / r.gw, maxH / r.gh))));
    const cv = drawPattern(r, cell);
    els.modalBody.appendChild(cv);

    els.modalFoot.innerHTML = [
      `拼豆总数 ${r.gridMetrics.totalCells}`,
      `孤立格子 ${r.gridMetrics.isolated}`,
      `连通区域 ${r.gridMetrics.regions}`,
      `平均区域面积 ${r.gridMetrics.avgArea.toFixed(2)}`,
      `最大区域面积 ${r.gridMetrics.maxArea}`,
      `MAE ${r.imageMetrics.mae.toFixed(2)}`,
      `PSNR ${r.imageMetrics.psnr === Infinity ? '∞' : r.imageMetrics.psnr.toFixed(2)} dB`
    ].map(t => `<span>${t}</span>`).join('');

    els.modal.hidden = false;
  }

  function openSource() {
    if (!state.cur) return;
    const { img } = state.cur;
    const maxW = Math.min(window.innerWidth * 0.78, 1080);
    const maxH = window.innerHeight * 0.70;
    const s = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1);
    const w = Math.round(img.naturalWidth * s);
    const h = Math.round(img.naturalHeight * s);

    state.modalKey = 'SRC';
    els.modalBadge.textContent = '◉';
    els.modalName.textContent = '原图';
    els.modalMeta.textContent = `${img.naturalWidth}×${img.naturalHeight} px · ${state.cur.name}`;
    els.modalExport.style.display = 'none';

    const cv = document.createElement('canvas');
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = w * dpr; cv.height = h * dpr;
    cv.style.width = w + 'px'; cv.style.height = h + 'px';
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, w, h);

    els.modalBody.innerHTML = '';
    els.modalBody.appendChild(cv);
    els.modalFoot.innerHTML = [
      `工作图 ${state.results ? state.results.size.w + '×' + state.results.size.h : '—'}`,
      `网格 ${state.results ? state.results.A.gw + '×' + state.results.A.gh : '—'}`,
      `颜色数 K ${state.opts.K}`,
      state.opts.useSlic ? 'SLIC + 边缘权重映射' : '块众数映射'
    ].map(t => `<span>${t}</span>`).join('');
    els.modal.hidden = false;
  }

  function closeModal() {
    els.modal.hidden = true;
    state.modalKey = null;
  }

  function exportPng() {
    const key = state.modalKey;
    if (!key || key === 'SRC' || !state.results) return;
    const r = state.results[key];
    const cv = drawPattern(r, 22);
    cv.toBlob(blob => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      const base = (state.cur ? state.cur.name : 'pattern').replace(/[\\/:*?"<>|\s]+/g, '_').slice(0, 40);
      a.download = `${base}_${key}_${r.gw}x${r.gh}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 3000);
    }, 'image/png');
  }

  /* ------------------------------------------------------------- 事件 */

  function bind() {
    // 视图切换
    els.viewTabs.addEventListener('click', (e) => {
      const btn = e.target.closest('button');
      if (!btn) return;
      state.view = btn.dataset.view;
      $$('#viewTabs button').forEach(b => b.classList.toggle('on', b === btn));
      if (state.results) renderAll();
    });

    // K
    els.kRange.addEventListener('input', () => {
      state.opts.K = +els.kRange.value;
      els.kVal.textContent = state.opts.K;
      scheduleRun(false);
    });

    // ΔE
    els.deRange.addEventListener('input', () => {
      state.opts.deltaE = +els.deRange.value;
      els.deVal.textContent = state.opts.deltaE.toFixed(1);
      scheduleRun(false);
    });

    // 清理阈值
    els.maRange.addEventListener('input', () => {
      state.opts.minArea = +els.maRange.value;
      els.maVal.textContent = state.opts.minArea;
      scheduleRun(false);
    });

    // 分段控件
    const seg = (el, fn) => el.addEventListener('click', (e) => {
      const btn = e.target.closest('button');
      if (!btn) return;
      Array.from(el.children).forEach(b => b.classList.toggle('on', b === btn));
      fn(btn.dataset.v);
      scheduleRun(true);
    });
    seg(els.gridSeg, v => { state.opts.gridW = +v; });
    seg(els.mapSeg, v => { state.opts.useSlic = v === 'slic'; });
    seg(els.resSeg, v => { state.res = +v; });

    // 开关
    els.mergeChk.addEventListener('change', () => {
      state.opts.doMerge = els.mergeChk.checked;
      scheduleRun(true);
    });
    els.cleanChk.addEventListener('change', () => {
      state.opts.doClean = els.cleanChk.checked;
      scheduleRun(true);
    });

    els.rerun.addEventListener('click', () => scheduleRun(true));
    els.srcView.addEventListener('click', openSource);

    // 上传：点击（不再用 label 包裹，避免原生转发 + 手动 click 触发两次把对话框顶掉）
    els.dropzone.addEventListener('click', () => els.fileInput.click());
    els.dropzone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); els.fileInput.click(); }
    });
    els.fileInput.addEventListener('change', () => {
      const f = els.fileInput.files && els.fileInput.files[0];
      loadFile(f);
      els.fileInput.value = '';      // 允许再次选择同一张
    });

    // 拖拽（整页接收）
    ['dragenter', 'dragover'].forEach(ev => {
      window.addEventListener(ev, (e) => {
        if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
        e.preventDefault();
        els.dropzone.classList.add('over');
      });
    });
    ['dragleave', 'drop'].forEach(ev => {
      window.addEventListener(ev, (e) => {
        e.preventDefault();
        if (ev === 'drop') {
          const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
          if (f) loadFile(f);
        }
        els.dropzone.classList.remove('over');
      });
    });

    // 粘贴
    document.addEventListener('paste', (e) => {
      const items = (e.clipboardData && e.clipboardData.items) || [];
      for (const it of items) {
        if (it.type && it.type.startsWith('image/')) {
          const blob = it.getAsFile();
          if (blob) loadFile(new File([blob], '粘贴的图片.png', { type: blob.type }));
          break;
        }
      }
    });

    // 弹层
    els.modalClose.addEventListener('click', closeModal);
    els.modal.addEventListener('click', (e) => { if (e.target === els.modal) closeModal(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeModal(); });
    els.modalExport.addEventListener('click', exportPng);

    // 窗口尺寸变化后按新宽度重绘卡片
    let rt = null;
    window.addEventListener('resize', () => {
      clearTimeout(rt);
      rt = setTimeout(() => { if (state.results) renderAll(); }, 160);
    });
  }

  /* --------------------------------------------------------------- 启动 */

  function boot() {
    // 支持 ?view=quant&open=C 直接定位，便于演示时定帧截图
    const params = new URLSearchParams(location.search);
    const v = params.get('view');
    if (v === 'quant') {
      state.view = 'quant';
      $$('#viewTabs button').forEach(b => b.classList.toggle('on', b.dataset.view === 'quant'));
    }
    const open = (params.get('open') || '').toUpperCase();
    if (['A', 'B', 'C', 'D'].includes(open)) state.pendingOpen = open;

    // 支持 ?k=32&grid=64&de=3&minarea=2&clean=1&res=480&map=block 直连某组参数
    const pick = params.get('sample');
    if (pick !== null) state.pendingSample = Math.max(0, parseInt(pick, 10) || 0);
    const num = (key, min, max, fallback) => {
      const v = parseFloat(params.get(key));
      return Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : fallback;
    };
    state.opts.K = num('k', 4, 64, state.opts.K);
    state.opts.gridW = num('grid', 8, 128, state.opts.gridW);
    state.opts.deltaE = num('de', 0, 15, state.opts.deltaE);
    state.opts.minArea = num('minarea', 0, 8, state.opts.minArea);
    state.res = num('res', 128, 640, state.res);
    if (params.get('clean') === '1') state.opts.doClean = true;
    if (params.get('map') === 'block') state.opts.useSlic = false;

    // 把参数同步到控件上
    els.kRange.value = state.opts.K; els.kVal.textContent = state.opts.K;
    els.deRange.value = state.opts.deltaE; els.deVal.textContent = state.opts.deltaE.toFixed(1);
    els.maRange.value = state.opts.minArea; els.maVal.textContent = state.opts.minArea;
    els.mergeChk.checked = state.opts.doMerge;
    els.cleanChk.checked = state.opts.doClean;
    Array.from(els.gridSeg.children).forEach(b => b.classList.toggle('on', +b.dataset.v === state.opts.gridW));
    Array.from(els.mapSeg.children).forEach(b => b.classList.toggle('on', (b.dataset.v === 'slic') === state.opts.useSlic));
    Array.from(els.resSeg.children).forEach(b => b.classList.toggle('on', +b.dataset.v === state.res));

    buildCards();
    buildSamples();
    bind();
    state.autoSrc = params.get('src') === '1';
    if (state.samples.length) selectSample(Math.min(state.pendingSample || 0, state.samples.length - 1));
  }

  boot();
})();
