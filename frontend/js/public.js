const MAX = 10;
let selected = [];                       // File[]
const $ = (id) => document.getElementById(id);
const HKEY = 'palmierscan_history';      // sessionStorage : effacé à la fermeture de l'onglet
const loadHist = () => { try { return JSON.parse(sessionStorage.getItem(HKEY)) || []; } catch (e) { return []; } };
const saveHist = (list) => { try { sessionStorage.setItem(HKEY, JSON.stringify(list.slice(0, 100))); } catch (e) {} };

function renderPreviews() {
  const box = $('previews'); box.replaceChildren();
  selected.forEach((f, i) => {
    const url = URL.createObjectURL(f);
    box.append(h('div', { class: 'thumb' },
      h('img', { src: url, alt: f.name, onload: () => URL.revokeObjectURL(url) }),
      h('button', { type: 'button', 'aria-label': 'Retirer ' + f.name, onclick: () => { selected.splice(i, 1); renderPreviews(); } }, '×'),
      h('span', {}, f.name)));
  });
  $('go').disabled = selected.length === 0;
  $('clear').hidden = selected.length === 0;
}
function addFiles(list) {
  for (const f of list) {
    if (!f.type.startsWith('image/')) { toast(f.name + ' n’est pas une image.'); continue; }
    if (selected.length >= MAX) { toast('Maximum ' + MAX + ' images par envoi.'); break; }
    selected.push(f);
  }
  renderPreviews();
}

function resultCard(r) {
  const seg = r.gradcam_url ? (() => {
    const img = h('img', { src: r.image_url, alt: 'Image analysée' });
    const b1 = h('button', { type: 'button', 'aria-pressed': 'true' }, 'Photo');
    const b2 = h('button', { type: 'button', 'aria-pressed': 'false' }, 'Zones suspectes');
    const set = (g) => { img.src = g ? r.gradcam_url : r.image_url; b1.setAttribute('aria-pressed', !g); b2.setAttribute('aria-pressed', g); };
    b1.onclick = () => set(false); b2.onclick = () => set(true);
    return [img, h('div', { class: 'seg' }, b1, b2)];
  })() : [h('img', { src: r.image_url, alt: 'Image analysée' })];

  const body = [];
  if (r.stage === 'success') {
    body.push(h('p', { class: 'diag' }, r.label));
    body.push(h('div', { class: 'meter' + (r.confidence < 0.7 ? ' low' : ''), role: 'img', 'aria-label': 'Confiance ' + pct(r.confidence) },
      h('i', { style: 'width:' + (r.confidence * 100).toFixed(1) + '%' })));
    body.push(h('div', { class: 'small muted' }, 'Confiance : ' + pct(r.confidence)));
    const alt = r.top3.slice(1).map((t) => t.label + ' ' + pct(t.probability));
    if (alt.length) body.push(h('div', { class: 'alt' }, h('span', {}, 'Autres hypothèses : '), alt.map((a) => h('span', {}, a))));
  } else {
    body.push(h('p', { class: 'diag' }, r.quality_alert ? 'Photo inexploitable' : 'Image hors sujet'));
    body.push(h('div', { class: 'alert bad' }, r.message));
  }
  r.warnings.forEach((w) => body.push(h('div', { class: 'alert warn' }, w)));
  return h('article', { class: 'card result' }, h('div', { class: 'imgbox' }, seg), h('div', {}, body));
}

function renderHistory() {
  const box = $('hist'); box.replaceChildren();
  const list = loadHist();
  if (!list.length) box.append(h('p', { class: 'muted' }, 'Aucun diagnostic pour l’instant : vos résultats apparaîtront ici.'));
  list.forEach((r) => box.append(h('div', { class: 'hist-item' }, h('img', { src: r.image_url, alt: '', loading: 'lazy' }),
    h('div', {}, h('strong', {}, r.stage === 'success' ? r.label : r.quality_alert ? 'Photo inexploitable' : 'Image hors sujet'),
      h('div', { class: 'muted' }, r.stage === 'success' ? pct(r.confidence) : '—'), h('div', { class: 'muted' }, fmtDate(r.created_at))))));
}

$('drop').addEventListener('click', () => $('file').click());
$('drop').addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); } });
$('file').addEventListener('change', (e) => { addFiles(e.target.files); e.target.value = ''; });
['dragenter', 'dragover'].forEach((ev) => $('drop').addEventListener(ev, (e) => { e.preventDefault(); $('drop').classList.add('over'); }));
['dragleave', 'drop'].forEach((ev) => $('drop').addEventListener(ev, (e) => { e.preventDefault(); $('drop').classList.remove('over'); }));
$('drop').addEventListener('drop', (e) => addFiles(e.dataTransfer.files));
$('clear').onclick = () => { selected = []; renderPreviews(); };

$('go').onclick = async () => {
  const form = new FormData(); selected.forEach((f) => form.append('files', f));
  $('go').disabled = true; $('status').replaceChildren(h('span', { class: 'spin' }), 'Analyse en cours…');
  try {
    const data = await api('/predict', { method: 'POST', form });
    const box = $('results'); box.replaceChildren(...data.results.map(resultCard));
    data.errors.forEach((e) => box.append(h('div', { class: 'alert bad' }, e.filename + ' : ' + e.error)));
    saveHist([...data.results, ...loadHist()]); renderHistory();
    selected = []; renderPreviews(); box.scrollIntoView({ behavior: 'smooth', block: 'start' });
    $('status').textContent = '';
  } catch (e) { $('status').textContent = ''; toast(e.message, 6000); $('go').disabled = selected.length === 0; }
};
renderPreviews(); renderHistory();
