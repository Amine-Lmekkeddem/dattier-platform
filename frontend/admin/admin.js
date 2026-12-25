const app = document.getElementById('app');
const TKEY = 'palmierscan_admin_token';
let token = sessionStorage.getItem(TKEY);
let CLASSES = [];
const STATUS_FR = { pending: 'À vérifier', confirmed: 'Confirmée', corrected: 'Corrigée', discarded: 'Écartée',
  running: 'En cours', deployed: 'Déployé', rejected: 'Rejeté', failed: 'Échec', production: 'Production', archived: 'Archivé' };
const STAGE_FR = { success: 'Prédite', quality_rejected: 'Rejet qualité', ood_rejected: 'Rejet hors-sujet' };
const badge = (s) => h('span', { class: 'badge ' + s }, STATUS_FR[s] || s);
const call = (p, o = {}) => api('/admin' + p, { ...o, token }).catch((e) => { if (e.status === 401) logout(); throw e; });
const qs = (o) => new URLSearchParams(Object.entries(o).filter(([, v]) => v !== '' && v != null && v !== false)).toString();

function logout() { sessionStorage.removeItem(TKEY); token = null; route(); }

// ------------------------------------------------------------ connexion
function loginView() {
  const err = h('div', { class: 'err', role: 'alert' });
  const u = h('input', { placeholder: 'Identifiant', autocomplete: 'username', 'aria-label': 'Identifiant' });
  const p = h('input', { type: 'password', placeholder: 'Mot de passe', autocomplete: 'current-password', 'aria-label': 'Mot de passe' });
  const submit = async (e) => {
    e.preventDefault(); err.textContent = '';
    try { const r = await api('/admin/login', { method: 'POST', body: { username: u.value, password: p.value } });
      token = r.token; sessionStorage.setItem(TKEY, token); location.hash = '#dashboard'; route();
    } catch (x) { err.textContent = x.message; }
  };
  app.replaceChildren(h('form', { class: 'login', onsubmit: submit }, h('h1', {}, 'Administration'),
    h('p', { class: 'muted' }, 'Accès réservé aux administrateurs.'), u, p, h('button', { class: 'btn primary', type: 'submit' }, 'Se connecter'), err));
}

// ------------------------------------------------------------ coquille
function shell(active, ...content) {
  const nav = [['dashboard', 'Tableau de bord'], ['predictions', 'Prédictions'], ['training', 'Apprentissage'], ['models', 'Modèles']];
  app.replaceChildren(h('div', { class: 'shell' },
    h('nav', { class: 'side', 'aria-label': 'Navigation' }, h('a', { class: 'brand', href: '#dashboard' }, 'Palmier', h('b', {}, 'Scan')),
      nav.map(([k, l]) => h('a', { class: 'nav', href: '#' + k, 'aria-current': k === active ? 'page' : null }, l)),
      h('button', { class: 'btn sm', style: 'margin-top:16px', onclick: logout }, 'Se déconnecter')),
    h('main', { class: 'content' }, content)));
}
const loading = () => h('p', { class: 'muted' }, h('span', { class: 'spin' }), 'Chargement…');
const statCard = (n, label, extra) => h('div', { class: 'card stat' }, h('b', {}, n), h('span', { class: 'muted small' }, label), extra);

// ------------------------------------------------------------ tableau de bord
async function dashboard() {
  shell('dashboard', h('h1', {}, 'Tableau de bord'), loading());
  const s = await call('/stats');
  const max = Math.max(1, ...s.by_class.map((c) => c.count)), maxd = Math.max(1, ...s.per_day.map((d) => d.count));
  const pctNew = Math.min(100, (s.new_images / s.threshold) * 100);
  const m = s.model;
  shell('dashboard', h('h1', {}, 'Tableau de bord'),
    !s.engine.available && h('div', { class: 'alert bad' }, 'Modèle indisponible : ' + (s.engine.error || 'artefacts manquants')),
    h('div', { class: 'stats' },
      statCard(s.total, 'prédictions au total'),
      statCard(s.review.corrected, 'corrigées'),
      statCard(s.review.pending, 'en attente de vérification', h('div', { class: 'small' }, s.to_check + ' à examiner en priorité')),
      statCard(s.review.confirmed, 'confirmées'),
      statCard(s.new_images + ' / ' + s.threshold, 'nouvelles images pour le prochain réentraînement',
        h('div', { class: 'progress', role: 'progressbar', 'aria-valuenow': s.new_images, 'aria-valuemax': s.threshold }, h('i', { style: 'width:' + pctNew + '%' })))),
    h('div', { class: 'cols' },
      h('section', { class: 'card' }, h('h2', {}, 'Prédictions par classe'),
        s.by_class.map((c) => h('div', { class: 'bar' }, h('span', {}, c.label), h('div', { class: 'track' }, h('i', { style: 'width:' + (c.count / max) * 100 + '%' })), h('span', {}, c.count))),
        h('p', { class: 'small muted' }, 'Rejetées : ' + s.rejected.quality + ' pour la qualité, ' + s.rejected.ood + ' hors-sujet.')),
      h('div', {},
        h('section', { class: 'card', style: 'margin-bottom:16px' }, h('h2', {}, 'Modèle en production'),
          m ? h('dl', {}, h('dt', {}, 'Version'), h('dd', {}, m.name), h('dt', {}, 'Origine'), h('dd', {}, m.source),
            h('dt', {}, 'Activé le'), h('dd', {}, fmtDate(m.activated_at)),
            h('dt', {}, 'Accuracy éval.'), h('dd', {}, m.metrics ? pct(m.metrics.accuracy) : 'non mesurée'),
            h('dt', {}, 'Réentraînement'), h('dd', {}, s.training_running ? badge('running') : s.last_cycle ? badge(s.last_cycle.status) : 'Aucun cycle'))
            : h('p', { class: 'muted' }, 'Aucun modèle enregistré.')),
        h('section', { class: 'card' }, h('h2', {}, 'Activité (14 jours)'),
          h('div', { class: 'days', role: 'img', 'aria-label': 'Prédictions par jour' }, s.per_day.map((d) => h('div', { title: d.day + ' : ' + d.count, style: 'height:' + (d.count / maxd) * 100 + '%' })))))));
}

// ------------------------------------------------------------ liste des prédictions
const F = { page: 1, status: '', stage: '', predicted_class: '', q: '', uncertain: false, sort: 'date_desc' };
async function predictionsView() {
  if (!CLASSES.length) CLASSES = await api('/classes');
  const sel = (key, opts) => h('select', { 'aria-label': key, onchange: (e) => { F[key] = e.target.value; F.page = 1; fill(); } },
    opts.map(([v, l]) => h('option', { value: v, selected: F[key] === v }, l)));
  const search = h('input', { type: 'search', placeholder: 'Rechercher (id, nom de fichier)', value: F.q,
    onchange: (e) => { F.q = e.target.value; F.page = 1; fill(); } });
  const unc = h('label', { class: 'small' }, h('input', { type: 'checkbox', checked: F.uncertain, onchange: (e) => { F.uncertain = e.target.checked; F.page = 1; fill(); } }), ' Incertaines / rejetées');
  const out = h('div', {}, loading());
  shell('predictions', h('h1', {}, 'Prédictions'),
    h('div', { class: 'filters' }, search,
      sel('status', [['', 'Tous statuts'], ['pending', 'À vérifier'], ['confirmed', 'Confirmées'], ['corrected', 'Corrigées'], ['discarded', 'Écartées']]),
      sel('stage', [['', 'Tous résultats'], ['success', 'Prédites'], ['quality_rejected', 'Rejet qualité'], ['ood_rejected', 'Rejet hors-sujet']]),
      sel('predicted_class', [['', 'Toutes classes'], ...CLASSES.map((c) => [c.name, c.label])]),
      sel('sort', [['date_desc', 'Plus récentes'], ['date_asc', 'Plus anciennes'], ['confidence_asc', 'Confiance croissante']]), unc), out);
  async function fill() {
    out.replaceChildren(loading());
    const d = await call('/predictions?' + qs({ ...F, page_size: 25 }));
    const rows = d.items.map((p) => h('tr', { class: 'click', tabindex: 0, onclick: () => (location.hash = '#prediction/' + p.id),
      onkeydown: (e) => e.key === 'Enter' && (location.hash = '#prediction/' + p.id) },
      h('td', {}, h('img', { class: 't', src: p.image_url, alt: '', loading: 'lazy' })), h('td', {}, fmtDate(p.created_at)),
      h('td', {}, p.stage === 'success' ? p.label : STAGE_FR[p.stage]), h('td', {}, p.confidence != null ? pct(p.confidence) : '—'),
      h('td', {}, badge(p.review_status)), h('td', {}, p.corrected_label || '')));
    const pages = Math.max(1, Math.ceil(d.total / d.page_size));
    out.replaceChildren(
      h('div', { class: 'tablewrap' }, h('table', {}, h('thead', {}, h('tr', {}, ['', 'Date', 'Résultat', 'Confiance', 'Statut', 'Classe corrigée'].map((t) => h('th', {}, t)))),
        h('tbody', {}, rows.length ? rows : h('tr', {}, h('td', { colspan: 6, class: 'muted' }, 'Aucune prédiction ne correspond à ces filtres.'))))),
      h('div', { class: 'pager' }, h('span', { class: 'muted small' }, d.total + ' résultat(s)'),
        h('button', { class: 'btn sm', disabled: F.page <= 1, onclick: () => { F.page--; fill(); } }, 'Précédent'),
        h('span', {}, F.page + ' / ' + pages),
        h('button', { class: 'btn sm', disabled: F.page >= pages, onclick: () => { F.page++; fill(); } }, 'Suivant')));
  }
  fill();
}

// ------------------------------------------------------------ détail + correction
async function predictionDetail(id) {
  if (!CLASSES.length) CLASSES = await api('/classes');
  shell('predictions', loading());
  const p = await call('/predictions/' + id);
  const select = h('select', { class: 'big', 'aria-label': 'Classe correcte' },
    h('option', { value: '' }, '— choisir la classe correcte —'),
    CLASSES.map((c) => h('option', { value: c.name, selected: (p.final_class || p.model_guess) === c.name }, c.label)));
  const comment = h('textarea', { rows: 2, placeholder: 'Commentaire (optionnel)', style: 'width:100%;margin-top:8px' });
  comment.value = p.review_comment || '';
  const send = async (action) => {
    if (action === 'validate' && !select.value) return toast('Choisissez d’abord la classe correcte.');
    if (action === 'discard' && !confirm('Écarter cette image ? Elle ne sera pas utilisée pour l’entraînement.')) return;
    try {
      const r = await call('/predictions/' + id + '/review', { method: 'POST', body: { action, label: select.value || null, comment: comment.value } });
      toast('Enregistré — nouvelles images : ' + r.new_images + ' / ' + r.threshold + (r.retraining_started ? ' · réentraînement lancé' : ''), 5000);
      predictionDetail(id);
    } catch (e) { toast(e.message, 6000); }
  };
  const row = (k, v) => [h('dt', {}, k), h('dd', {}, v)];
  const probs = p.probabilities && Object.entries(p.probabilities).sort((a, b) => b[1] - a[1]);
  shell('predictions', h('p', {}, h('a', { href: '#predictions' }, '← Retour à la liste')), h('h1', {}, 'Prédiction ' + p.id.slice(0, 8)),
    h('div', { class: 'detail' },
      h('div', {}, h('img', { src: p.image_url, alt: 'Image originale' }), p.gradcam_url && h('img', { src: p.gradcam_url, alt: 'Grad-CAM', style: 'margin-top:10px' })),
      h('div', {},
        h('section', { class: 'card', style: 'margin-bottom:14px' }, h('h2', {}, 'Résultat du modèle'), h('dl', {},
          row('Résultat', STAGE_FR[p.stage]), row('Classe prédite', p.label || '—'), row('Confiance calibrée', pct(p.confidence)),
          p.model_guess && row('Hypothèse du modèle', classes_label(p.model_guess) + ' (' + pct(p.model_guess_confidence) + ')'),
          row('Fichier', p.filename), row('Soumise le', fmtDate(p.created_at)), row('Version du modèle', p.model_version),
          row('Alertes qualité', p.quality_issues.length ? p.quality_issues.join(' ') : 'Aucune'),
          row('Détection OOD', p.ood_detail ? (p.ood_detail.is_ood ? 'Hors distribution' : 'Dans la distribution') +
            ' · ratio distance ' + (p.ood_detail.distance_ratio ?? 0).toFixed(2) : '—'),
          p.quality_metrics && row('Netteté / luminosité', Number(p.quality_metrics.sharpness).toFixed(1) + ' / ' + Number(p.quality_metrics.mean_brightness).toFixed(0))),
          probs && h('div', { style: 'margin-top:12px' }, probs.slice(0, 5).map(([k, v]) => h('div', { class: 'bar' }, h('span', {}, classes_label(k)), h('div', { class: 'track' }, h('i', { style: 'width:' + v * 100 + '%' })), h('span', {}, (v * 100).toFixed(0) + '%'))))),
        h('section', { class: 'card', style: 'margin-bottom:14px' }, h('h2', {}, 'Vérification'),
          h('p', {}, badge(p.review_status), p.reviewed_by ? ' par ' + p.reviewed_by + ', ' + fmtDate(p.reviewed_at) : ''),
          p.stage !== 'success' && h('p', { class: 'small muted' }, 'Image rejetée par le pipeline : vous pouvez la labelliser si elle est exploitable, ou l’écarter.'),
          select, comment,
          h('div', { class: 'actions' }, h('button', { class: 'btn primary', onclick: () => send('validate') }, 'Valider cette classe'),
            h('button', { class: 'btn danger', onclick: () => send('discard') }, 'Écarter l’image'))),
        h('section', { class: 'card' }, h('h2', {}, 'Historique des modifications'),
          p.logs.length ? h('table', {}, h('tbody', {}, p.logs.slice().reverse().map((l) => h('tr', {},
            h('td', {}, fmtDate(l.created_at)), h('td', {}, l.admin),
            h('td', {}, { confirm: 'Confirmée', correct: 'Corrigée', discard: 'Écartée' }[l.action] + ' : ' + (classes_label(l.previous_class) || '—') + ' → ' + (classes_label(l.new_class) || '—') + (l.comment ? ' — ' + l.comment : '')))))) :
            h('p', { class: 'muted' }, 'Aucune modification.')))));
}
const classes_label = (n) => (CLASSES.find((c) => c.name === n) || {}).label || n;

// ------------------------------------------------------------ apprentissage
async function trainingView() {
  shell('training', h('h1', {}, 'Apprentissage continu'), loading());
  const t = await call('/training');
  const trig = h('button', { class: 'btn primary', disabled: t.running || t.new_images < t.threshold, onclick: async () => {
    try { await call('/training/trigger', { method: 'POST' }); toast('Réentraînement lancé.'); trainingView(); } catch (e) { toast(e.message, 6000); } } }, 'Lancer maintenant');
  const m = (x) => (x ? 'acc ' + pct(x.accuracy) + ' · F1 ' + pct(x.macro_f1) + ' (n=' + x.n_eval + ')' : '—');
  shell('training', h('h1', {}, 'Apprentissage continu'),
    h('section', { class: 'card', style: 'margin-bottom:16px' }, h('h2', {}, t.new_images + ' / ' + t.threshold + ' nouvelles images validées'),
      h('div', { class: 'progress' }, h('i', { style: 'width:' + Math.min(100, (t.new_images / t.threshold) * 100) + '%' })),
      h('p', { class: 'muted small' }, 'Le cycle démarre automatiquement dès ' + t.threshold + ' nouvelles images corrigées ou confirmées (mode auto : ' + (t.auto ? 'activé' : 'désactivé') + '). Les images déjà utilisées restent dans le dataset global mais ne comptent plus.'),
      t.running ? h('p', {}, badge('running'), ' Un cycle est en cours…') : trig, ' ', h('button', { class: 'btn', onclick: trainingView }, 'Actualiser')),
    h('h2', {}, 'Cycles'), h('div', { class: 'tablewrap' }, h('table', {}, h('thead', {}, h('tr', {}, ['#', 'Début', 'Statut', 'Images', 'Production', 'Candidat', 'Détail'].map((x) => h('th', {}, x)))),
      h('tbody', {}, t.cycles.length ? t.cycles.map((c) => h('tr', {}, h('td', {}, c.id), h('td', {}, fmtDate(c.started_at)), h('td', {}, badge(c.status)), h('td', {}, c.n_new_samples),
        h('td', {}, m(c.production_metrics)), h('td', {}, m(c.candidate_metrics)), h('td', { class: 'small' }, c.message))) : h('tr', {}, h('td', { colspan: 7, class: 'muted' }, 'Aucun cycle pour l’instant.'))))));
}

// ------------------------------------------------------------ modèles
async function modelsView() {
  shell('models', h('h1', {}, 'Versions du modèle'), loading());
  const list = await call('/models');
  shell('models', h('h1', {}, 'Versions du modèle'), h('p', { class: 'muted' }, 'Chaque version est conservée : en cas de régression, réactivez la précédente.'),
    h('div', { class: 'tablewrap' }, h('table', {}, h('thead', {}, h('tr', {}, ['Version', 'Statut', 'Origine', 'Créée', 'Accuracy', 'F1 macro', ''].map((x) => h('th', {}, x)))),
      h('tbody', {}, list.map((v) => h('tr', {}, h('td', {}, v.name), h('td', {}, badge(v.status)), h('td', {}, v.source), h('td', {}, fmtDate(v.created_at)),
        h('td', {}, v.metrics ? pct(v.metrics.accuracy) : '—'), h('td', {}, v.metrics ? pct(v.metrics.macro_f1) : '—'),
        h('td', {}, v.status === 'archived' && h('button', { class: 'btn sm', onclick: async () => {
          if (!confirm('Réactiver ' + v.name + ' en production ?')) return;
          try { await call('/models/' + v.id + '/activate', { method: 'POST' }); toast(v.name + ' est en production.'); modelsView(); } catch (e) { toast(e.message, 6000); } } }, 'Réactiver'))))))));
}

// ------------------------------------------------------------ routage
async function route() {
  if (!token) return loginView();
  if (!CLASSES.length) { try { CLASSES = await api('/classes'); } catch (e) { /* ignoré */ } }
  const [page, arg] = (location.hash.slice(1) || 'dashboard').split('/');
  try {
    if (page === 'prediction' && arg) await predictionDetail(arg);
    else if (page === 'predictions') await predictionsView();
    else if (page === 'training') await trainingView();
    else if (page === 'models') await modelsView();
    else await dashboard();
  } catch (e) { if (e.status !== 401) shell('', h('div', { class: 'alert bad' }, e.message)); }
}
window.addEventListener('hashchange', route);
route();
