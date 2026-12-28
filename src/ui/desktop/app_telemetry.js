const HIST_N = 90;
const H = {
  gpu0: [], gpu0_mem: [], vram: [], ram: [], cpu: [], cpu_p: [], cpu_e: [],
  gpu1: [], disk_r: [], disk_w: [], tps: [], threads: []
};
let sel = 'gpu0', paused = false, lastData = null, lossTab = 'loss';
const pushH = (arr, v) => { arr.push(v); if (arr.length > HIST_N) arr.shift(); };
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');

function fmtDur(sec) {
  if (!isFinite(sec) || sec < 0) return '--';
  sec = Math.round(sec);
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return h > 0 ? `${h}h ${String(m).padStart(2,'0')}m` : `${m}m ${String(s).padStart(2,'0')}s`;
}

function fitCv(cv) {
  const r = cv.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(10, Math.round(r.width * dpr)), h = Math.max(10, Math.round(r.height * dpr));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return { ctx: cv.getContext('2d'), w, h, dpr };
}

function drawSeries(cv, series, maxVal, unit, grid = true) {
  const { ctx, w, h, dpr } = fitCv(cv);
  ctx.clearRect(0, 0, w, h);
  if (grid) {
    ctx.strokeStyle = '#1c2430'; ctx.lineWidth = Math.max(1, dpr * 0.7);
    for (let i = 1; i < 4; i++) {
      const y = (h * i) / 4;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    for (let i = 1; i < 6; i++) {
      const x = (w * i) / 6;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
  }
  const padT = grid ? 16 * dpr : 2, padB = 2;
  const plotH = h - padT - padB;
  for (const s of series) {
    const data = s.data;
    if (!data || data.length < 2) continue;
    ctx.beginPath();
    for (let i = 0; i < data.length; i++) {
      const x = (w * (HIST_N - data.length + i)) / (HIST_N - 1);
      const y = padT + plotH * (1 - Math.max(0, Math.min(1, data[i] / maxVal)));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = s.color; ctx.lineWidth = (grid ? 1.8 : 1.3) * dpr; ctx.stroke();
    if (s.fill) {
      const xLast = w, xFirst = (w * (HIST_N - data.length)) / (HIST_N - 1);
      ctx.lineTo(xLast, h); ctx.lineTo(xFirst, h); ctx.closePath();
      ctx.fillStyle = s.fill; ctx.fill();
    }
  }
  if (grid && unit) {
    ctx.fillStyle = '#8b949e'; ctx.font = `${10 * dpr}px ui-monospace,monospace`;
    ctx.fillText(`${maxVal}${unit}`, 6 * dpr, 11 * dpr);
  }
}

function drawLossChart(cv, tr) {
  const { ctx, w, h, dpr } = fitCv(cv);
  ctx.clearRect(0, 0, w, h);
  const lh = tr.loss_hist || [], eh = tr.eval_hist || [];
  if (lh.length < 2 && eh.length < 1) {
    ctx.fillStyle = '#6e7681'; ctx.font = `${11.5 * dpr}px ui-monospace,monospace`;
    ctx.fillText('Waiting for [VK-TRAIN] step loss data…', 14 * dpr, h / 2);
    return;
  }
  let minY = Infinity, maxY = -Infinity, minX = Infinity, maxX = -Infinity;
  let hasMtp = false;
  for (const p of lh) {
    minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]);
    minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
    if (p.length >= 6 && p[5] > 0) { hasMtp = true; minY = Math.min(minY, p[5]); maxY = Math.max(maxY, p[5]); }
  }
  for (const p of eh) { minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]); minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]); }
  if (minX === maxX) maxX = minX + 1;
  const padY = Math.max(0.15, (maxY - minY) * 0.1);
  minY = Math.max(0, minY - padY * 0.5); maxY = maxY + padY;
  const L = 44 * dpr, R = 14 * dpr, T = 18 * dpr, B = 22 * dpr;
  const pw = w - L - R, ph = h - T - B;
  const sx = x => L + pw * ((x - minX) / (maxX - minX));
  const sy = y => T + ph * (1 - (y - minY) / (maxY - minY));

  ctx.strokeStyle = '#1c2430'; ctx.lineWidth = 1;
  ctx.fillStyle = '#8b949e'; ctx.font = `${9.5 * dpr}px ui-monospace,monospace`;
  for (let i = 0; i <= 4; i++) {
    const val = minY + ((maxY - minY) * i) / 4;
    const y = sy(val);
    ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke();
    ctx.fillText(val.toFixed(2), 4 * dpr, y + 3 * dpr);
  }
  ctx.fillText(`step ${minX}`, L, h - 6 * dpr);
  ctx.fillText(`step ${maxX}`, w - R - 54 * dpr, h - 6 * dpr);

  if (hasMtp && lh.length >= 2) {
    ctx.save();
    ctx.setLineDash([4 * dpr, 3 * dpr]);
    ctx.beginPath();
    let started = false;
    lh.forEach(p => {
      if (p.length >= 6 && p[5] > 0) {
        if (!started) { ctx.moveTo(sx(p[0]), sy(p[5])); started = true; }
        else ctx.lineTo(sx(p[0]), sy(p[5]));
      }
    });
    ctx.strokeStyle = '#ffa657'; ctx.lineWidth = 1.4 * dpr; ctx.stroke();
    ctx.restore();
  }
  if (lh.length >= 2) {
    ctx.beginPath();
    lh.forEach((p, i) => { if (i === 0) ctx.moveTo(sx(p[0]), sy(p[1])); else ctx.lineTo(sx(p[0]), sy(p[1])); });
    ctx.strokeStyle = '#58a6ff'; ctx.lineWidth = 1.9 * dpr; ctx.stroke();
  }
  if (eh.length >= 1) {
    ctx.beginPath();
    eh.forEach((p, i) => { if (i === 0) ctx.moveTo(sx(p[0]), sy(p[1])); else ctx.lineTo(sx(p[0]), sy(p[1])); });
    ctx.strokeStyle = '#3fb950'; ctx.lineWidth = 2.0 * dpr; ctx.stroke();
    for (const p of eh) {
      ctx.beginPath(); ctx.arc(sx(p[0]), sy(p[1]), 3.5 * dpr, 0, Math.PI * 2);
      ctx.fillStyle = '#3fb950'; ctx.fill();
    }
  }
  ctx.fillStyle = '#58a6ff'; ctx.fillText('— Train Loss', L + 4 * dpr, 12 * dpr);
  ctx.fillStyle = '#3fb950'; ctx.fillText('● Val Loss', L + 98 * dpr, 12 * dpr);
  if (hasMtp) { ctx.fillStyle = '#ffa657'; ctx.fillText('--- t+2 MTP', L + 182 * dpr, 12 * dpr); }
}

const barRow = (k, v, pct, col) =>
  `<div class="pbar"><span class="k">${esc(k)}</span><div class="t"><i style="width:${Math.max(0,Math.min(100,pct)).toFixed(1)}%;background:${col}"></i></div><span class="v">${esc(v)}</span></div>`;
const statBox = (k, v) => `<div class="stat"><div class="stat-k">${esc(k)}</div><div class="stat-v">${esc(v)}</div></div>`;

function buildCoreGrid(cpu) {
  const g = $('coresGrid');
  if (g.children.length === cpu.threads) return;
  g.innerHTML = '';
  for (let i = 0; i < cpu.threads; i++) {
    const isp = cpu.is_p[i] === 1;
    const d = document.createElement('div');
    d.className = `core-box ${isp ? 'p' : 'e'}`;
    d.innerHTML = `<div class="core-lbl"><span class="${isp ? 'tag-p' : 'tag-e'}">${isp ? 'P' : 'E'}${i}</span><span id="ct_${i}">0%</span></div><div class="core-cv-wrap"><canvas class="core-cv" id="cc_${i}"></canvas></div>`;
    g.appendChild(d);
  }
}

function renderDetail(d) {
  const g0 = d.gpus[0] || {};
  const g1 = d.gpus[1] || null;
  const cpu = d.cpu, ram = d.ram, tr = d.trainer;
  const cD = d.disks[0] || {}, fD = d.disks[1] || {};
  const isCpu = (sel === 'cpu');
  $('coresGrid').classList.toggle('hide', !isCpu);
  $('detExtra').classList.toggle('hide', isCpu);

  if (sel === 'gpu0') {
    $('dt_t').textContent = `GPU 0 — ${g0.name || 'No discrete GPU'}`;
    $('dt_s').textContent = `RDNA 3 • VRAM ${(g0.vram_used_mb/1024).toFixed(2)} / ${(g0.vram_total_mb/1024).toFixed(1)} GB • ${g0.clk_gfx_mhz||0} MHz SCLK / ${g0.clk_mem_mhz||0} MHz MCLK`;
    drawSeries($('mainCv'), [
      { data: H.gpu0, color: '#3fb950', fill: 'rgba(63,185,80,0.16)' },
      { data: H.gpu0_mem, color: '#d2a8ff' }
    ], 100, '%');
    const vpct = g0.vram_total_mb > 0 ? (100 * g0.vram_used_mb / g0.vram_total_mb) : 0;
    const ppct = (g0.power_w || 0) / 355 * 100;
    $('detExtra').innerHTML =
      `<div class="sec-lbl"><span>RDNA 3 Engines &amp; Hardware Sensors ${g0.has_adl ? '(ADL2 Live)' : '(PDH)'}</span><span style="color:#8b949e;text-transform:none">Green: GFX/Compute • Purple: MemCtrl</span></div>` +
      barRow('GFX / Compute', `${(g0.util_gfx||0).toFixed(1)}% (PDH C:${(g0.util_compute||0).toFixed(0)}%)`, g0.util_gfx||0, '#3fb950') +
      barRow('3D / Copy', `3D:${(g0.util_3d||0).toFixed(1)}%  Copy:${(g0.util_copy||0).toFixed(1)}%`, Math.max(g0.util_3d||0, g0.util_copy||0), '#58a6ff') +
      barRow('Mem Controller', `${(g0.util_mem||0).toFixed(1)}%`, g0.util_mem||0, '#d2a8ff') +
      barRow('Dedicated VRAM', `${(g0.vram_used_mb/1024).toFixed(2)} / ${(g0.vram_total_mb/1024).toFixed(1)} GB`, vpct, '#58a6ff') +
      barRow('Board Power', `${(g0.power_w||0).toFixed(0)} W / 355 W TDP`, ppct, (g0.power_w||0)>300?'#ffa657':'#3fb950') +
      barRow('Edge / Hotspot', `${g0.temp_edge_c||0}°C / ${g0.temp_hotspot_c||0}°C`, (g0.temp_hotspot_c||g0.temp_edge_c||0)/110*100, (g0.temp_hotspot_c||0)>92?'#f85149':'#ffa657') +
      barRow('VRAM Temp / Fan', `${g0.temp_mem_c||0}°C  •  ${g0.fan_rpm||0} RPM (${g0.fan_pct||0}%)`, g0.fan_pct||0, '#79c0ff');
    $('statsGrid').innerHTML =
      statBox('GFX Util', `${(g0.util_gfx||0).toFixed(1)}%`) +
      statBox('SCLK / MCLK', `${g0.clk_gfx_mhz||0} / ${g0.clk_mem_mhz||0}`) +
      statBox('Edge / Hot / Mem', `${g0.temp_edge_c||0}° / ${g0.temp_hotspot_c||0}° / ${g0.temp_mem_c||0}°`) +
      statBox('Power / Volt', `${g0.power_w||0}W / ${g0.voltage_mv||0}mV`);
  } else if (sel === 'cpu') {
    $('dt_t').textContent = cpu.brand;
    $('dt_s').textContent = `${cpu.p_cores}P + ${cpu.e_cores}E = ${cpu.threads} threads • Blue: P-cores • Purple: E-cores`;
    drawSeries($('mainCv'), [
      { data: H.cpu, color: '#58a6ff', fill: 'rgba(88,166,255,0.14)' },
      { data: H.cpu_p, color: '#3fb950' },
      { data: H.cpu_e, color: '#d2a8ff' }
    ], 100, '%');
    buildCoreGrid(cpu);
    for (let i = 0; i < cpu.threads; i++) {
      const el = $(`ct_${i}`); if (el) el.textContent = `${cpu.per_thread[i].toFixed(0)}%`;
      const cc = $(`cc_${i}`);
      if (cc) drawSeries(cc, [{ data: H.threads[i], color: cpu.is_p[i] ? '#58a6ff' : '#d2a8ff', fill: cpu.is_p[i] ? 'rgba(88,166,255,0.18)' : 'rgba(210,168,255,0.18)' }], 100, '', false);
    }
    $('statsGrid').innerHTML =
      statBox('Total CPU', `${cpu.total.toFixed(1)}%`) +
      statBox('P-Core Avg', `${cpu.p_avg.toFixed(1)}%`) +
      statBox('E-Core Avg', `${cpu.e_avg.toFixed(1)}%`) +
      statBox('Kernel / Shale', `${cpu.kernel.toFixed(1)}% / ${tr.proc_cpu_pct.toFixed(1)}%`);
  } else if (sel === 'mem') {
    $('dt_t').textContent = 'VRAM & System Memory';
    $('dt_s').textContent = `Blue: VRAM % • Green: System RAM %`;
    drawSeries($('mainCv'), [
      { data: H.vram, color: '#58a6ff', fill: 'rgba(88,166,255,0.15)' },
      { data: H.ram, color: '#3fb950' }
    ], 100, '%');
    const vpct = g0.vram_total_mb > 0 ? 100 * g0.vram_used_mb / g0.vram_total_mb : 0;
    const spct = g0.shared_total_mb > 0 ? 100 * g0.shared_used_mb / g0.shared_total_mb : 0;
    const shpct = ram.total_gb > 0 ? 100 * (tr.proc_ram_mb / 1024) / ram.total_gb : 0;
    $('detExtra').innerHTML =
      `<div class="sec-lbl"><span>Memory Breakdown</span></div>` +
      barRow('GPU0 VRAM', `${(g0.vram_used_mb/1024).toFixed(2)} / ${(g0.vram_total_mb/1024).toFixed(1)} GB`, vpct, '#58a6ff') +
      barRow('GPU0 Shared', `${(g0.shared_used_mb/1024).toFixed(2)} / ${(g0.shared_total_mb/1024).toFixed(1)} GB`, spct, '#d2a8ff') +
      barRow('System RAM', `${ram.used_gb.toFixed(1)} / ${ram.total_gb.toFixed(1)} GB`, ram.pct, '#3fb950') +
      barRow('shale.exe WS', `${tr.proc_ram_mb.toFixed(0)} MB (PID ${tr.pid||'-'})`, shpct * 4, '#ffa657');
    $('statsGrid').innerHTML =
      statBox('VRAM Used', `${(g0.vram_used_mb/1024).toFixed(2)} GB`) +
      statBox('VRAM Budget', `${(g0.vram_budget_mb/1024).toFixed(2)} GB`) +
      statBox('RAM Used', `${ram.used_gb.toFixed(1)} GB`) +
      statBox('shale.exe RAM', `${tr.proc_ram_mb.toFixed(0)} MB`);
  } else if (sel === 'gpu1') {
    $('dt_t').textContent = `GPU 1 — ${g1 ? g1.name : 'Not detected'}`;
    $('dt_s').textContent = g1 ? `Integrated Graphics • Shared ${(g1.shared_used_mb/1024).toFixed(2)} / ${(g1.shared_total_mb/1024).toFixed(1)} GB` : 'Unavailable';
    drawSeries($('mainCv'), [{ data: H.gpu1, color: '#ffa657', fill: 'rgba(255,166,87,0.16)' }], 100, '%');
    $('detExtra').innerHTML = g1 ? (
      `<div class="sec-lbl"><span>Intel UHD 770 Engines (PDH)</span></div>` +
      barRow('3D Engine', `${g1.util_3d.toFixed(1)}%`, g1.util_3d, '#ffa657') +
      barRow('Compute', `${g1.util_compute.toFixed(1)}%`, g1.util_compute, '#58a6ff') +
      barRow('Copy', `${g1.util_copy.toFixed(1)}%`, g1.util_copy, '#3fb950') +
      barRow('Shared Memory', `${(g1.shared_used_mb/1024).toFixed(2)} / ${(g1.shared_total_mb/1024).toFixed(1)} GB`, g1.shared_total_mb>0?100*g1.shared_used_mb/g1.shared_total_mb:0, '#d2a8ff')
    ) : '<div class="sub">No secondary GPU detected.</div>';
    $('statsGrid').innerHTML =
      statBox('UHD Util', g1 ? `${g1.util_gfx.toFixed(1)}%` : '--') +
      statBox('3D', g1 ? `${g1.util_3d.toFixed(1)}%` : '--') +
      statBox('Compute', g1 ? `${g1.util_compute.toFixed(1)}%` : '--') +
      statBox('Shared', g1 ? `${(g1.shared_used_mb/1024).toFixed(2)} GB` : '--');
  } else if (sel === 'disk') {
    const mx = Math.max(50, ...H.disk_r, ...H.disk_w);
    $('dt_t').textContent = 'Storage — C:\\ NVMe & F:\\ USB3 HDD';
    $('dt_s').textContent = 'Green: Read MB/s • Orange: Write MB/s (combined)';
    drawSeries($('mainCv'), [
      { data: H.disk_r, color: '#3fb950', fill: 'rgba(63,185,80,0.14)' },
      { data: H.disk_w, color: '#ffa657' }
    ], Math.ceil(mx / 10) * 10, ' MB/s');
    $('detExtra').innerHTML =
      `<div class="sec-lbl"><span>Drives &amp; Throughput</span></div>` +
      barRow('C:\\ Capacity', `${cD.used_gb.toFixed(0)} / ${cD.total_gb.toFixed(0)} GB (${cD.free_gb.toFixed(0)} free)`, cD.total_gb>0?100*cD.used_gb/cD.total_gb:0, '#58a6ff') +
      barRow('C:\\ R / W', `R:${cD.read_mbs.toFixed(1)}  W:${cD.write_mbs.toFixed(1)} MB/s`, Math.min(100,(cD.read_mbs+cD.write_mbs)/5), '#3fb950') +
      barRow('F:\\ Capacity', `${fD.used_gb.toFixed(0)} / ${fD.total_gb.toFixed(0)} GB (${fD.free_gb.toFixed(0)} free)`, fD.total_gb>0?100*fD.used_gb/fD.total_gb:0, '#d2a8ff') +
      barRow('F:\\ R / W', `R:${fD.read_mbs.toFixed(1)}  W:${fD.write_mbs.toFixed(1)} MB/s`, Math.min(100,(fD.read_mbs+fD.write_mbs)/2), '#ffa657');
    $('statsGrid').innerHTML =
      statBox('C: Free', `${cD.free_gb.toFixed(0)} GB`) +
      statBox('F: Free', `${fD.free_gb.toFixed(0)} GB`) +
      statBox('Read', `${(cD.read_mbs+fD.read_mbs).toFixed(1)} MB/s`) +
      statBox('Write', `${(cD.write_mbs+fD.write_mbs).toFixed(1)} MB/s`);
  } else if (sel === 'trn') {
    const mx = Math.max(10000, ...H.tps);
    const tokStr = tr.cached_tokens >= 1e9 ? `${(tr.cached_tokens/1e9).toFixed(2)}B` : `${(tr.cached_tokens/1e6).toFixed(1)}M`;
    $('dt_t').textContent = `Shale Trainer (${tr.opt})`;
    $('dt_s').textContent = `Throughput history • ${tr.flags || ''} • Corpus: ${tokStr} tokens`;
    drawSeries($('mainCv'), [{ data: H.tps, color: '#58a6ff', fill: 'rgba(88,166,255,0.16)' }], Math.ceil(mx / 10000) * 10000, ' tok/s');
    const pct = tr.total_steps > 0 ? 100 * tr.step / tr.total_steps : 0;
    $('detExtra').innerHTML =
      `<div class="sec-lbl"><span>Training Run Details</span></div>` +
      barRow('Progress', `${tr.step} / ${tr.total_steps} (${pct.toFixed(1)}%)`, pct, '#3fb950') +
      barRow('QAT Alpha', `${(tr.qat_a||0).toFixed(2)}`, (tr.qat_a||0)*100, '#d2a8ff') +
      (tr.moe_info ? `<div class="sub" style="margin-top:4px;color:#79c0ff">${esc(tr.moe_info)}</div>` : '') +
      `<div class="sub" style="margin-top:4px">${esc(tr.data_info || '')}</div>` +
      `<div class="sub">${esc(tr.eval_info || '')}</div>` +
      `<div class="sub" style="color:#ffa657">${esc(tr.last_ckpt || '')}</div>` +
      `<div class="sub" style="color:#3fb950">${esc(tr.last_export || '')}</div>`;
    $('statsGrid').innerHTML =
      statBox('Train Loss', tr.train_loss > 0 ? tr.train_loss.toFixed(4) : '--') +
      statBox('Best Train', tr.best_train_loss > 0 ? tr.best_train_loss.toFixed(4) : '--') +
      statBox('Best Val', tr.best_val_loss > 0 ? tr.best_val_loss.toFixed(4) : '--') +
      statBox('ETA', fmtDur(tr.eta_s));
  }
}

function updateUI(d) {
  lastData = d;
  const g0 = d.gpus[0] || {};
  const g1 = d.gpus[1] || null;
  const cpu = d.cpu, ram = d.ram, tr = d.trainer;
  const cD = d.disks[0] || {}, fD = d.disks[1] || {};

  pushH(H.gpu0, g0.util_gfx || 0);
  pushH(H.gpu0_mem, g0.util_mem || 0);
  pushH(H.vram, g0.vram_total_mb > 0 ? (100 * g0.vram_used_mb / g0.vram_total_mb) : 0);
  pushH(H.ram, ram.pct || 0);
  pushH(H.cpu, cpu.total || 0);
  pushH(H.cpu_p, cpu.p_avg || 0);
  pushH(H.cpu_e, cpu.e_avg || 0);
  pushH(H.gpu1, g1 ? (g1.util_gfx || 0) : 0);
  pushH(H.disk_r, (cD.read_mbs || 0) + (fD.read_mbs || 0));
  pushH(H.disk_w, (cD.write_mbs || 0) + (fD.write_mbs || 0));
  pushH(H.tps, tr.tok_s || 0);
  if (H.threads.length !== cpu.threads) H.threads = Array.from({ length: cpu.threads }, () => []);
  for (let i = 0; i < cpu.threads; i++) pushH(H.threads[i], cpu.per_thread[i] || 0);

  $('st').textContent = `Live @ 1 Hz • LAN: ${d.lan_url} • Uptime: ${fmtDur(d.uptime_s)}`;
  const bt = $('b_trn');
  if (tr.running) { bt.className = 'badge run'; bt.textContent = `Trainer: step ${tr.step}/${tr.total_steps}`; }
  else if (tr.finished) { bt.className = 'badge on'; bt.textContent = 'Trainer: Finished'; }
  else { bt.className = 'badge warn'; bt.textContent = 'Trainer: Idle'; }

  $('cs_gpu0').textContent = `${(g0.util_gfx||0).toFixed(0)}% | ${g0.temp_edge_c||0}°C | ${g0.power_w||0}W`;
  $('cs_mem').textContent = `V:${(g0.vram_used_mb/1024).toFixed(1)}G R:${ram.used_gb.toFixed(1)}G`;
  $('cs_cpu').textContent = `${cpu.total.toFixed(0)}% (P:${cpu.p_avg.toFixed(0)} E:${cpu.e_avg.toFixed(0)})`;
  $('cs_gpu1').textContent = g1 ? `${g1.util_gfx.toFixed(0)}%` : 'N/A';
  $('cs_disk').textContent = `R:${((cD.read_mbs||0)+(fD.read_mbs||0)).toFixed(1)} W:${((cD.write_mbs||0)+(fD.write_mbs||0)).toFixed(1)} MB/s`;
  $('cs_trn').textContent = tr.step > 0 ? `${tr.train_loss.toFixed(3)} • ${(tr.tok_s/1000).toFixed(1)}k/s` : (tr.running ? 'Starting…' : 'Idle');

  drawSeries($('sp_gpu0'), [{ data: H.gpu0, color: '#3fb950', fill: 'rgba(63,185,80,0.2)' }], 100, '', false);
  drawSeries($('sp_mem'), [{ data: H.vram, color: '#58a6ff' }, { data: H.ram, color: '#3fb950' }], 100, '', false);
  drawSeries($('sp_cpu'), [{ data: H.cpu, color: '#58a6ff', fill: 'rgba(88,166,255,0.2)' }], 100, '', false);
  drawSeries($('sp_gpu1'), [{ data: H.gpu1, color: '#ffa657', fill: 'rgba(255,166,87,0.2)' }], 100, '', false);
  drawSeries($('sp_disk'), [{ data: H.disk_r, color: '#3fb950' }, { data: H.disk_w, color: '#ffa657' }], Math.max(50, ...H.disk_r, ...H.disk_w), '', false);
  drawSeries($('sp_trn'), [{ data: H.tps, color: '#58a6ff', fill: 'rgba(88,166,255,0.2)' }], Math.max(10000, ...H.tps), '', false);

  $('sysBox').innerHTML =
    `<div class="sys-h">System Info</div>` +
    `<div class="sys-r"><span class="sys-k">CPU</span><span class="sys-v">${cpu.p_cores}P+${cpu.e_cores}E (${cpu.threads}T)</span></div>` +
    `<div class="sys-r"><span class="sys-k">VRAM</span><span class="sys-v">${(g0.vram_used_mb/1024).toFixed(1)}/${(g0.vram_total_mb/1024).toFixed(0)} GB</span></div>` +
    `<div class="sys-r"><span class="sys-k">RAM</span><span class="sys-v">${ram.used_gb.toFixed(1)}/${ram.total_gb.toFixed(0)} GB</span></div>` +
    `<div class="sys-r"><span class="sys-k">shale PID</span><span class="sys-v">${tr.pid||'—'}</span></div>` +
    `<div class="sys-r"><span class="sys-k">SCLK</span><span class="sys-v">${g0.clk_gfx_mhz||0} MHz</span></div>` +
    `<div class="sys-r"><span class="sys-k">Hotspot</span><span class="sys-v">${g0.temp_hotspot_c||0}°C</span></div>` +
    `<div class="sys-r"><span class="sys-k">F:\\ Free</span><span class="sys-v">${(fD.free_gb||0).toFixed(0)} GB</span></div>`;

  renderDetail(d);

  const pct = tr.total_steps > 0 ? (100 * tr.step / tr.total_steps) : 0;
  $('trTitle').textContent = tr.run_name ? `Training Progress — ${tr.run_name}` : 'Training Progress';
  $('trBar').style.width = `${Math.min(100, pct).toFixed(2)}%`;
  $('trBarTxt').textContent = `${tr.step} / ${tr.total_steps} (${pct.toFixed(1)}%)`;
  $('trBanner').textContent = tr.opt ? `opt=${tr.opt} • flags=${tr.flags||'—'}` : 'Waiting for training log…';
  if (tr.mtp_loss > 0) {
    $('tk_loss').textContent = 'Train / MTP Loss';
    $('ts_loss').textContent = `${tr.train_loss.toFixed(3)} / ${tr.mtp_loss.toFixed(3)}`;
  } else {
    $('tk_loss').textContent = 'Train Loss';
    $('ts_loss').textContent = tr.train_loss > 0 ? tr.train_loss.toFixed(4) : '--';
  }
  $('ts_val').textContent = tr.val_loss > 0 ? `${tr.val_loss.toFixed(4)} / ${tr.val_ppl.toFixed(1)}` : '--';
  $('ts_tps').textContent = tr.tok_s > 0 ? `${(tr.tok_s/1000).toFixed(1)}k tok/s` : '--';
  $('ts_lr').textContent = tr.lr > 0 ? tr.lr.toExponential(2) : '--';
  if (tr.moe_load) {
    $('tk_qat').textContent = 'QAT / MoE Load';
    $('ts_qat').textContent = `${(tr.qat_a||0).toFixed(2)} • ${tr.moe_load}`;
  } else {
    $('tk_qat').textContent = 'QAT Alpha';
    $('ts_qat').textContent = `${(tr.qat_a||0).toFixed(2)}`;
  }
  $('ts_eta').textContent = `${fmtDur(tr.elapsed_s)} / ${fmtDur(tr.eta_s)}`;

  if (lossTab === 'loss') drawLossChart($('lossCv'), tr);
  else if (lossTab === 'mod') {
    $('modelsTb').innerHTML = (d.models || []).map(m =>
      `<tr><td>${esc(m.name)}</td><td class="r">${m.size_mb.toFixed(1)}</td><td class="r">${esc(m.modified)}</td></tr>`
    ).join('') || '<tr><td colspan="3" class="sub">No .sil files yet</td></tr>';
  }
  syncChatDropdowns(d);

  const tail = tr.log_tail || [];
  $('logInfo').textContent = `${tail.length} lines`;
  const logsEl = $('logs');
  const nearBot = logsEl.scrollHeight - logsEl.scrollTop - logsEl.clientHeight < 60;
  logsEl.innerHTML = tail.map(ln => {
    let cls = '';
    if (ln.includes('[EVAL]')) cls = 'ln-ev';
    else if (ln.includes('[CKPT]')) cls = 'ln-ck';
    else if (ln.includes('[EXPORT]')) cls = 'ln-ex';
    else if (ln.includes('[DATA]')) cls = 'ln-dt';
    else if (ln.includes('[VK-TRAIN]')) cls = 'ln-tr';
    return cls ? `<span class="${cls}">${esc(ln)}</span>` : esc(ln);
  }).join('\n');
  if ($('autoScr').checked && nearBot) logsEl.scrollTop = logsEl.scrollHeight;
}

async function poll() {
  if (!paused) {
    try {
      const r = await fetch('/api/stats?t=' + Date.now(), { cache: 'no-store' });
      if (r.ok) updateUI(await r.json());
    } catch (e) {
      $('st').textContent = 'Disconnected from monitor server — retrying…';
    }
  }
  setTimeout(poll, 1000);
}

