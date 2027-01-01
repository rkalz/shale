function isSupersededModel(name) {
  const n = (name || '').toLowerCase();
  if (n.endsWith('_q4.sil')) return true;
  if (n.includes('_chat') || n.includes('_grpo') || n.includes('_crema')) {
    return n.includes('300m') || n.includes('_v6_') || n.includes('_v5_') || n.includes('_v4_') ||
           n.includes('_v3_') || n.includes('_v2_') || n.includes('_v1_');
  }
  return n.includes('_base') || n.includes('_s1') || n.includes('_s2') || n.includes('_s3') ||
         n.includes('_step') || n.includes('_anneal') || n.includes('_wsm') || n.includes('_p1') ||
         n.includes('_sft') || n.includes('_rft') || n.includes('_orpo') || n.includes('_think') ||
         n.includes('300m') || n.includes('_v6_') || n.includes('_v5_') || n.includes('_v4_') ||
         n.includes('_v3_') || n.includes('_v2_') || n.includes('_v1_');
}
function parseWaveNum(name) {
  const m = (name || '').match(/_w(\d+)(?:_|\.)/i);
  return m ? parseInt(m[1], 10) : -1;
}
function modelTierRank(name) {
  const n = (name || '').toLowerCase();
  if (n.includes('_merged_t158.sil')) return 4;
  if (n.includes('_hybrid_t158.sil')) return 3;
  if (n.includes('_branch_chat_t158.sil')) return 2;
  if (n.includes('_t158.sil')) return 1;
  return 0;
}
let chatBusy = false, chatInitDone = false;
let chatHistory = [];
function syncChatDropdowns(d, force = false) {
  const showAll = $('chShowAll') ? $('chShowAll').checked : false;
  const allMs = (d.models || [])
    .filter(m => m.name && m.name.endsWith('.sil') && !m.name.includes('_fp32.sil') && !m.name.includes('_ckpt_'))
    .slice()
    .sort((a, b) => {
      const wd = parseWaveNum(b.name) - parseWaveNum(a.name);
      if (wd !== 0) return wd;
      const td = modelTierRank(b.name) - modelTierRank(a.name);
      if (td !== 0) return td;
      return ((b.mtime || 0) - (a.mtime || 0)) || a.name.localeCompare(b.name);
    });
  let ms = showAll ? allMs : allMs.filter(m => !isSupersededModel(m.name));
  if (!showAll && ms.length < 2 && allMs.length > 0) ms = allMs.slice(0, Math.min(3, allMs.length));
  const bs = d.bpes || [];
  const msKey = (showAll ? '1:' : '0:') + ms.map(m => `${m.name}@${m.mtime || 0}`).join('|'), bsKey = bs.join('|');
  const mSel = $('chModel'), bSel = $('chBpe');
  if (force || mSel.dataset.k !== msKey) {
    const prev = mSel.value;
    mSel.dataset.k = msKey;
    mSel.innerHTML = ms.map(m => {
      const lbl = m.modified ? `${m.name} (${m.modified})` : m.name;
      return `<option value="${esc(m.name)}" title="${esc(lbl)}">${esc(lbl)}</option>`;
    }).join('');
    if (ms.some(m => m.name === prev)) mSel.value = prev;
    else if (ms.length > 0) mSel.value = ms[0].name;
    if (!chatInitDone) {
      const cf = $('chChatFmt'), mn = mSel.value || '';
      if (cf) cf.checked = !(mn.includes('_base') || mn.includes('_s1') || mn.includes('_s2') || mn.includes('_s3') || mn.includes('_step'));
    }
  }
  if (bSel.dataset.k !== bsKey) {
    const prev = bSel.value;
    bSel.dataset.k = bsKey;
    bSel.innerHTML = bs.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join('');
    if (bs.includes(prev)) bSel.value = prev;
    else if (!chatInitDone) autoPickBpe();
  }
  const rPacks = d.rag_packs || [];
  const rpSel = $('chRagPack');
  const rpKey = rPacks.join('|');
  if (rpSel && rpSel.dataset.k !== rpKey) {
    const prev = rpSel.value;
    rpSel.dataset.k = rpKey;
    const opts = ['<option value="all_v7">Hybrid v2 (Auto)</option>']
      .concat(rPacks.map(n => `<option value="${esc(n)}">${esc(n)}</option>`));
    rpSel.innerHTML = opts.join('');
    if (prev === 'all_v7' || rPacks.includes(prev)) rpSel.value = prev;
  }
  $('chRag').disabled = !d.rag_available;
  if (rpSel) rpSel.disabled = !d.rag_available;
  chatInitDone = true;
}
function autoPickBpe() {
  const mn = $('chModel').value || '';
  const opts = Array.from($('chBpe').options).map(o => o.value);
  const want = ((mn.includes('v7') || mn.includes('moe')) ? opts.find(o => o.includes('32k')) :
               ((mn.includes('300m') || mn.includes('v6')) ? opts.find(o => o.includes('16k')) : opts.find(o => o.includes('8k')))) || opts[0];
  if (want) $('chBpe').value = want;
  const cf = $('chChatFmt');
  if (cf) cf.checked = !(mn.includes('_base') || mn.includes('_s1') || mn.includes('_s2') || mn.includes('_s3') || mn.includes('_step'));
}
$('chModel').onchange = autoPickBpe;
if ($('chShowAll')) $('chShowAll').onchange = () => { if (lastData) syncChatDropdowns(lastData, true); };
function addChatMsg(cls, text, st) {
  const el = document.createElement('div');
  el.className = 'msg ' + cls;
  if (cls === 'a' && typeof text === 'string') {
    const thinkParts = [];
    let hasUnclosed = false;
    let rem = text.replace(/<think>([\s\S]*?)<\/(?:think|thought)>/gi, (_, body) => {
      const tb = (body || '').trim();
      if (tb) thinkParts.push(tb);
      return '';
    });
    const mOpen = rem.match(/<think>([\s\S]*)$/i);
    if (mOpen) {
      hasUnclosed = true;
      const tb = (mOpen[1] || '').replace(/<\/?(?:think|thought)>/gi, '').trim();
      if (tb) thinkParts.push(tb);
      rem = rem.slice(0, mOpen.index);
    }
    const visible = rem.replace(/<\/?(?:think|thought)>/gi, '').trim();
    if (thinkParts.length > 0 || hasUnclosed) {
      const thinkBody = thinkParts.join('\n\n');
      const det = document.createElement('details');
      det.className = 'think-box';
      const sum = document.createElement('summary');
      sum.textContent = hasUnclosed ? `Reasoning (unclosed, ${thinkBody.length} chars)` : `Reasoning (${thinkBody.length} chars)`;
      const pre = document.createElement('pre');
      pre.className = 'think-pre';
      pre.textContent = thinkBody;
      det.appendChild(sum);
      det.appendChild(pre);
      el.appendChild(det);
      const ans = document.createElement('div');
      ans.textContent = visible || (hasUnclosed ? '' : '(no final answer)');
      el.appendChild(ans);
    } else {
      el.textContent = visible || text;
    }
  } else {
    el.textContent = text;
  }
  if (st) {
    const s = document.createElement('div');
    s.className = 'msg-st';
    s.textContent = st;
    el.appendChild(s);
  }
  const box = $('chatMsgs');
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
}
if ($('chThink')) {
  $('chThink').onchange = () => {
    if ($('chThink').checked && Number($('chTok').value) <= 160) $('chTok').value = '384';
  };
}
function stripThinkText(text) {
  if (typeof text !== 'string') return '';
  const cleaned = text.replace(/<think>[\s\S]*?<\/think>/gi, '').replace(/<think>[\s\S]*$/i, '').trim();
  return cleaned || text.replace(/<\/?think>/gi, '').trim();
}
function buildHistoryPayload(maxChars = 4800) {
  const kept = [];
  let total = 0;
  for (let i = chatHistory.length - 1; i >= 0; i--) {
    const m = chatHistory[i];
    if (!m || !m.content || (m.role !== 'user' && m.role !== 'assistant')) continue;
    const len = m.content.length;
    if (total + len > maxChars) break;
    kept.push({ role: m.role, content: m.content });
    total += len;
  }
  kept.reverse();
  while (kept.length > 0 && kept[0].role !== 'user') kept.shift();
  return kept;
}
async function sendChat() {
  if (chatBusy) return;
  const prompt = $('chPrompt').value.trim();
  if (!prompt) return;
  const model = $('chModel').value, bpe = $('chBpe').value;
  if (!model || !bpe) { addChatMsg('e', 'No model or tokenizer selected.'); return; }
  const useThink = $('chThink') ? $('chThink').checked : false;
  const sendPrompt = useThink
    ? 'Think step by step inside <think>...</think>, then give a clear final answer.\n\n' + prompt
    : prompt;
  chatBusy = true; $('btnSend').disabled = true; $('chatStatus').textContent = 'Generating…';
  $('chPrompt').value = '';
  addChatMsg('u', prompt);
  try {
    const r = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model, bpe, backend: $('chBe').value, kv: 'fp32',
        prompt: sendPrompt, tokens: Number($('chTok').value) || 160,
        temp: Number($('chTemp').value), top_p: 0.9, min_p: 0.08,
        no_repeat_ngram: 4, use_rag: $('chRag').checked,
        inject_date: $('chDate') ? $('chDate').checked : false,
        rag_pack: $('chRagPack') ? $('chRagPack').value : 'all_v7',
        rag_k: Number($('chRagK') ? $('chRagK').value : 3) || 3,
        chat_fmt: $('chChatFmt') ? $('chChatFmt').checked : true,
        history: buildHistoryPayload()
      })
    });
    const j = await r.json();
    if (j.ok) {
      chatHistory.push({ role: 'user', content: prompt });
      chatHistory.push({ role: 'assistant', content: stripThinkText(j.reply || '') });
      addChatMsg('a', j.reply || '(empty reply)', `${model} • ${j.stats || (j.elapsed_ms + ' ms')}`);
      $('chatStatus').textContent = `Done in ${j.elapsed_ms} ms`;
    } else {
      addChatMsg('e', j.error || 'Generation failed');
      $('chatStatus').textContent = 'Error';
    }
  } catch (e) {
    addChatMsg('e', 'Request failed: ' + e);
    $('chatStatus').textContent = 'Error';
  } finally {
    chatBusy = false; $('btnSend').disabled = false; $('chPrompt').focus();
  }
}
$('btnSend').onclick = sendChat;
$('btnChatClr').onclick = () => {
  chatHistory = [];
  $('chatMsgs').innerHTML = '';
  $('chatStatus').textContent = 'Ready';
};
$('chPrompt').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); } };

let moeData = null;
async function loadMoeMap() {
  try {
    const r = await fetch('/api/moe?t=' + Date.now(), { cache: 'no-store' });
    if (r.ok) moeData = await r.json();
  } catch (e) {
    moeData = { available: false };
  }
  renderMoeMap();
}
function renderMoeMap() {
  const msg = $('moeMsg'), grid = $('moeGrid'), det = $('moeDet'), catSel = $('moeCat');
  if (!moeData || !moeData.available) {
    msg.textContent = 'Staged: 22-subdomain moe_probes_v7.tsv + --inspect-moe ready to run as soon as v7_moe15b_s1 finishes.';
    grid.innerHTML = ''; det.textContent = '';
    return;
  }
  const cats = moeData.categories || [];
  const cKey = cats.map(c => c.name).join('|');
  if (catSel.dataset.k !== cKey) {
    catSel.dataset.k = cKey;
    catSel.innerHTML = '<option value="-1">All Sub-Domains</option>' +
      cats.map((c, i) => `<option value="${i}">${esc(c.name)} (ppl ${c.ppl})</option>`).join('');
  }
  const metric = $('moeMetric').value;
  const ci = Number(catSel.value);
  const layers = moeData.layers || [];
  let maxV = 0.001;
  const valOf = ex => {
    if (metric === 'pct') return ci >= 0 && ex.by_cat_pct ? ex.by_cat_pct[ci] : ex.pct;
    if (metric === 'ramp') return ci >= 0 && ex.by_cat_ramp ? ex.by_cat_ramp[ci] : ex.ramp;
    if (metric === 'ko_dloss') return ci >= 0 && ex.by_cat_ko ? ex.by_cat_ko[ci] : ex.ko_dloss;
    return ex.act_pct;
  };
  for (const ly of layers) for (const ex of ly.experts) maxV = Math.max(maxV, Math.abs(valOf(ex)));
  msg.textContent = `L=${moeData.n_layers} E=${moeData.n_experts} top_k=${moeData.top_k} • ideal=${moeData.ideal_load_pct}% • knockout=${moeData.has_knockout?'ON':'OFF'}`;
  let html = '<table style="font-size:9.5px;text-align:center"><thead><tr><th>L</th>';
  for (let e = 0; e < (moeData.n_experts || 0); e++) html += `<th>E${e}</th>`;
  html += '</tr></thead><tbody>';
  for (const ly of layers) {
    html += `<tr><td style="color:#8b949e">${ly.layer}</td>`;
    for (const ex of ly.experts) {
      const v = valOf(ex);
      const t = Math.max(0, Math.min(1, Math.abs(v) / maxV));
      const bg = metric === 'ko_dloss' && v > 0 ? `rgba(248,81,73,${(0.12 + 0.78 * t).toFixed(2)})`
               : `rgba(56,139,253,${(0.10 + 0.80 * t).toFixed(2)})`;
      html += `<td style="background:${bg};cursor:pointer;padding:2px 3px" data-l="${ly.layer}" data-e="${ex.e}">${v.toFixed(metric==='pct'?1:metric==='act_pct'?0:2)}</td>`;
    }
    html += '</tr>';
  }
  html += '</tbody></table>';
  grid.innerHTML = html;
  grid.querySelectorAll('td[data-l]').forEach(td => {
    td.onclick = () => {
      const l = Number(td.dataset.l), e = Number(td.dataset.e);
      const ly = layers.find(x => x.layer === l);
      const ex = ly ? ly.experts.find(x => x.e === e) : null;
      if (!ex) return;
      const topCat = cats[ex.top_cat] ? cats[ex.top_cat].name : ('#' + ex.top_cat);
      const toks = (ex.top_tokens || []).map(t => JSON.stringify(t)).join(', ');
      det.textContent = `L${l} E${e} [${ex.role}] • load=${ex.pct}% • RAMP=${ex.ramp} • ΔLoss=${ex.ko_dloss} • act=${ex.act_pct}% • top=${topCat} (${(ex.top_share*100).toFixed(0)}%) • toks: ${toks}`;
    };
  });
}
$('btnMoeRefresh').onclick = loadMoeMap;
$('moeMetric').onchange = renderMoeMap;
$('moeCat').onchange = renderMoeMap;

function setRightTab(t) {
  lossTab = t;
  $('ct_loss').classList.toggle('act', t === 'loss');
  $('ct_mod').classList.toggle('act', t === 'mod');
  $('ct_moe').classList.toggle('act', t === 'moe');
  $('ct_chat').classList.toggle('act', t === 'chat');
  $('lossWrap').classList.toggle('hide', t !== 'loss');
  $('modelsBox').classList.toggle('hide', t !== 'mod');
  $('moeBox').classList.toggle('hide', t !== 'moe');
  $('logPanel').classList.toggle('hide', t === 'chat');
  $('chatPanel').classList.toggle('hide', t !== 'chat');
  if (t === 'loss' && lastData) drawLossChart($('lossCv'), lastData.trainer);
  if (t === 'mod' && lastData) updateUI(lastData);
  if (t === 'moe') loadMoeMap();
}

['gpu0','mem','cpu','gpu1','disk','trn'].forEach(k => {
  $('c_' + k).onclick = () => {
    sel = k;
    ['gpu0','mem','cpu','gpu1','disk','trn'].forEach(j => $('c_' + j).classList.toggle('sel', j === k));
    if (lastData) renderDetail(lastData);
  };
});
$('m_split').onclick = () => { $('wrap').style.gridTemplateColumns = ''; $('tmPanel').classList.remove('hide'); $('rightCol').classList.remove('hide'); setRightTab(lossTab === 'chat' ? 'loss' : lossTab); ['m_split','m_tm','m_logs','m_chat'].forEach(id=>$(id).classList.toggle('act',id==='m_split')); };
$('m_tm').onclick = () => { $('wrap').style.gridTemplateColumns = '1fr'; $('tmPanel').classList.remove('hide'); $('rightCol').classList.add('hide'); ['m_split','m_tm','m_logs','m_chat'].forEach(id=>$(id).classList.toggle('act',id==='m_tm')); };
$('m_logs').onclick = () => { $('wrap').style.gridTemplateColumns = '1fr'; $('tmPanel').classList.add('hide'); $('rightCol').classList.remove('hide'); setRightTab('loss'); ['m_split','m_tm','m_logs','m_chat'].forEach(id=>$(id).classList.toggle('act',id==='m_logs')); };
$('m_chat').onclick = () => { $('wrap').style.gridTemplateColumns = ''; $('tmPanel').classList.remove('hide'); $('rightCol').classList.remove('hide'); setRightTab('chat'); ['m_split','m_tm','m_logs','m_chat'].forEach(id=>$(id).classList.toggle('act',id==='m_chat')); };
$('ct_loss').onclick = () => setRightTab('loss');
$('ct_mod').onclick = () => setRightTab('mod');
$('ct_moe').onclick = () => setRightTab('moe');
$('ct_chat').onclick = () => setRightTab('chat');
$('btnPause').onclick = () => { paused = !paused; $('btnPause').textContent = paused ? 'Resume' : 'Pause'; };
$('btnBot').onclick = () => { const el = $('logs'); el.scrollTop = el.scrollHeight; };
window.onresize = () => { if (lastData) { renderDetail(lastData); if (lossTab === 'loss') drawLossChart($('lossCv'), lastData.trainer); } };
poll();
