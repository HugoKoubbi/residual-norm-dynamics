"""Readable small-multiple figures and text-cluster bootstrap summaries for certainty."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import REPO_ROOT, safe_model_dirname
from .results import code_state, now_iso, read_json, write_json

PANELS = [("GPT-2",), ("SmolLM2", "SmolLM3"), ("Qwen2.5",), ("Qwen3",), ("Qwen3.5",), ("Mistral",)]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
METRICS = ("entropy", "certainty", "top1", "top5", "top20", "nll", "accuracy", "js_final", "agreement", "rms", "copy_rate", "stable_fraction")


def family(mid):
    for name in ("Qwen3.5", "Qwen2.5", "Qwen3", "SmolLM2", "SmolLM3", "Mistral"):
        if name.lower() in mid.lower():
            return name
    return "GPT-2"


def label(m):
    name = m['model_id'].split('/')[-1].replace('-Base', '')
    return name + (' *' if m['model_dtype'] != 'float32' else '')


def corr(x, y):
    a, b = np.ravel(x).astype(float), np.ravel(y).astype(float)
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return float((a @ b) / den) if den > 1e-20 else float('nan')


def associations(x, y):
    """Remove depth categorically, then token fixed effects; also compare paired changes."""
    xc, yc = x-x.mean(1, keepdims=True), y-y.mean(1, keepdims=True)
    dx, dy = np.diff(x, axis=0), np.diff(y, axis=0)
    return np.array([corr(x, y), corr(xc, yc),
                     corr(xc-xc.mean(0, keepdims=True), yc-yc.mean(0, keepdims=True)),
                     corr(dx-dx.mean(1, keepdims=True), dy-dy.mean(1, keepdims=True))])


def stable_onset(agreement):
    stable = np.logical_and.accumulate(agreement[::-1].astype(bool), axis=0)[::-1]
    return stable.argmax(axis=0)


def save(fig, path):
    # Model names contain decimal points (e.g. Qwen3.5-0.8B); append, do not replace a suffix.
    fig.savefig(str(path)+'.png', dpi=170, bbox_inches='tight', facecolor='white')
    fig.savefig(str(path)+'.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def style():
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
                         'legend.fontsize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .18, 'lines.linewidth': 2,
                         'pdf.fonttype': 42, 'savefig.dpi': 170})


def load_models(run):
    result = []
    for path in (run/'models').glob('*/manifest.json'):
        m = read_json(path)
        if m['status'] != 'complete':
            continue
        with np.load(path.parent/'certainty.npz', allow_pickle=False) as f:
            m['z'] = {k: f[k] for k in f.files}
        from .results import read_jsonl
        samples = read_jsonl(path.parent/'samples.jsonl')
        z = m['z']
        expected_shape = (m['num_layers'] + 1, m['n_tokens'])
        for key in METRICS:
            if key in ('copy_rate', 'stable_fraction'):
                continue
            if z[key].shape != expected_shape or not np.isfinite(z[key]).all():
                raise ValueError(f'Invalid {key} shape or values in {path.parent}')
        if not np.all(z['agreement'][-1] == 1) or np.max(z['js_final'][-1]) > 1e-5:
            raise ValueError(f'Final distribution check failed in {path.parent}')
        if not (np.all(z['top1'] <= z['top5'] + 1e-6)
                and np.all(z['top5'] <= z['top20'] + 1e-6)
                and np.all(z['top20'] <= 1 + 1e-5)):
            raise ValueError(f'Invalid probability masses in {path.parent}')
        if len(samples) != m['n_sequences'] or not np.array_equal(
                np.concatenate([s['target_ids'] for s in samples]), z['target_ids']):
            raise ValueError(f'Sampled target alignment failed in {path.parent}')
        current_ids = np.concatenate([s['token_ids'] for s in samples])
        m['z']['copy_rate'] = (m['z']['argmax'] == current_ids[None]).astype(float)
        m['z']['stable_fraction'] = np.logical_and.accumulate(
            m['z']['agreement'][::-1].astype(bool), axis=0)[::-1].astype(float)
        m['path'] = path.parent
        m['family'] = family(m['model_id'])
        result.append(m)
    order = [f for panel in PANELS for f in panel]
    return sorted(result, key=lambda m: (order.index(m['family']), m['parameter_count']))


def summarize(m, n_boot=500):
    z = m['z']
    sids = np.unique(z['sample_index'])
    groups = [np.flatnonzero(z['sample_index'] == i) for i in sids]
    rng = np.random.default_rng(2107)
    draws = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    curves = {}
    for key in METRICS:
        # Equal text weighting, including when short texts have fewer sampled positions.
        seq = np.stack([z[key][:, g].mean(1) for g in groups], axis=1)
        boot = seq[:, draws].mean(-1)
        curves[key] = (seq.mean(1), *np.quantile(boot, [.025, .975], axis=1))
    x, y = np.log(z['rms'].clip(1e-30)), z['certainty']
    assoc = associations(x, y)
    boot_corr = np.array([associations(x[:, idx], y[:, idx])
                          for idx in (np.concatenate([groups[j] for j in d]) for d in draws)])
    ci = np.nanquantile(boot_corr, [.025, .975], axis=0)
    onset = stable_onset(z['agreement'])
    summary = dict(model=m['model_id'], label=label(m), family=m['family'], layers=m['num_layers'],
                   width=m['width'], dtype=m['model_dtype'], texts=m['n_sequences'], positions=m['n_tokens'],
                   final_top1=float(curves['top1'][0][-1]), final_accuracy=float(curves['accuracy'][0][-1]),
                   initial_entropy=float(curves['entropy'][0][0]), final_entropy=float(curves['entropy'][0][-1]),
                   final_certainty=float(curves['certainty'][0][-1]),
                   initial_copy_rate=float(curves['copy_rate'][0][0]),
                   final_copy_rate=float(curves['copy_rate'][0][-1]),
                   peak_entropy_layer=int(curves['entropy'][0].argmax()),
                   peak_entropy=float(curves['entropy'][0].max()),
                   norm_amplification=float(curves['rms'][0][-1]/curves['rms'][0][0]),
                   median_stable_layer=float(np.median(onset)),
                   median_stable_depth=float(np.median(onset)/m['num_layers']),
                   final_logit_max_abs_error=m['final_logit_max_abs_error'])
    for i, key in enumerate(('pooled', 'within_layer', 'layer_and_token', 'paired_change')):
        summary[key] = assoc[i]
        summary[key+'_lo'], summary[key+'_hi'] = ci[:, i]
    m.update(curves=curves, summary=summary, assoc=assoc, assoc_ci=ci)
    return summary


def audit_reference_norms(m, runs_root):
    """Cross-check identical positions against an existing, compatible forward-norm run."""
    result = dict(model=m['model_id'], reference='', status='not_available', max_relative_error=None)
    pattern = '*/models/'+safe_model_dirname(m['model_id'])+'/token_norms.npz'
    for path in sorted(runs_root.glob(pattern), reverse=True):
        ref = read_json(path.parent/'manifest.json')
        cfg = ref.get('resolved_config', {})
        if (ref.get('status') != 'complete' or ref.get('corpus', {}).get('sha256') != m['corpus_sha256']
                or ref.get('model_dtype') != m['model_dtype']
                or ref.get('model_revision', {}).get('resolved_sha') != m['model_revision']
                or cfg.get('max_length') != m['config']['max_length']
                or ref.get('num_samples') != m['n_sequences']):
            continue
        with np.load(path, allow_pickle=False) as old:
            lookup = {(int(s), int(p)): i for i, (s, p) in enumerate(zip(old['sample_index'], old['position']))}
            z = m['z']
            ix = [lookup[(int(s), int(p))] for s, p in zip(z['sample_index'], z['position'])]
            norms = old['l2'][::2, ix]/np.sqrt(m['width'])
            error = float(np.max(np.abs(norms-z['rms'])/np.maximum(norms, 1e-12)))
        result.update(reference=str(path), status='passed' if error < 1e-5 else 'failed', max_relative_error=error)
        if result['status'] == 'failed':
            raise ValueError(f'New norms disagree with {path}: relative error {error}')
        break
    return result


def family_plot(models, metric, ylabel, title, out, ylim=None):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout='constrained')
    fig.suptitle(title, fontsize=19, weight='bold')
    for ax, panel in zip(axes.flat, PANELS):
        members = [m for m in models if m['family'] in panel]
        ax.set_title(' / '.join(panel), weight='bold')
        for i, m in enumerate(members):
            x = np.arange(m['num_layers']+1)/m['num_layers']
            mean, lo, hi = m['curves'][metric]
            ax.plot(x, mean, color=COLORS[i], label=label(m))
            ax.fill_between(x, lo, hi, color=COLORS[i], alpha=.12, linewidth=0)
        ax.set(xlabel='Fraction of layers completed', ylabel=ylabel, xlim=(0, 1))
        if ylim:
            ax.set_ylim(*ylim)
        if members:
            ax.legend(loc='best', framealpha=.9)
    fig.supxlabel(f'{models[0]["n_sequences"]} texts • up to {models[0]["positions_per_text"]} positions per text • shaded: 95% text-bootstrap interval • * bfloat16', fontsize=10)
    save(fig, out)


def correlation_plot(models, out):
    fig, axes = plt.subplots(1, 4, figsize=(18, max(7, len(models)*.38)), sharey=True, layout='constrained')
    titles = ['All layers pooled', 'Within each layer', 'Layer + token effects removed', 'Consecutive-layer changes']
    for j, ax in enumerate(axes):
        for i, m in enumerate(models):
            v = m['assoc'][j]
            lo, hi = m['assoc_ci'][:, j]
            ax.plot([lo, hi], [i, i], color='#0072B2', lw=2)
            ax.plot(v, i, 'o', color='#0072B2', ms=5)
        ax.axvline(0, color='0.5', lw=1)
        ax.set(xlim=(-1, 1), xlabel='Pearson correlation', title=titles[j])
        ax.set_xticks([-1, -.5, 0, .5, 1])
    axes[0].set_yticks(range(len(models)), [label(m) for m in models])
    axes[0].invert_yaxis()
    fig.suptitle('Does a larger residual norm accompany greater certainty?', fontsize=19, weight='bold')
    fig.supxlabel('log(RMS norm) versus 1 − entropy / log(vocabulary size) • bars: 95% bootstrap over whole texts\nChanges are centered within each transition; associations are descriptive, not causal.', fontsize=11)
    save(fig, out)


def distribution_plot(models, out):
    rows = int(np.ceil(len(models)/4))
    fig, axes = plt.subplots(rows, 4, figsize=(18, rows*3.1), squeeze=False, layout='constrained')
    for ax, m in zip(axes.flat, models):
        c = m['curves']
        a, b, d = [c[k][0] for k in ('top1', 'top5', 'top20')]
        ax.stackplot(np.arange(m['num_layers']+1)/m['num_layers'], a, b-a, d-b, 1-d,
                     colors=['#0072B2', '#56B4E9', '#E69F00', '#e0e3e6'])
        ax.set(title=label(m), ylim=(0, 1), xlim=(0, 1), xlabel='Fraction of layers', ylabel='Probability mass')
        ax.set_yticks([0, .5, 1])
    for ax in list(axes.flat)[len(models):]:
        ax.set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(
        ['#0072B2', '#56B4E9', '#E69F00', '#e0e3e6'], ['Most likely token', 'Ranks 2–5', 'Ranks 6–20', 'Remaining vocabulary'])],
        loc='outside lower center', ncol=4)
    fig.suptitle('How the sampling distribution concentrates across layers', fontsize=20, weight='bold')
    save(fig, out)


def individual(m, out):
    z, c, L = m['z'], m['curves'], m['num_layers']
    x = np.arange(L+1)
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), layout='constrained')
    fig.suptitle(label(m)+'  |  prediction formation across layers', fontsize=19, weight='bold')
    settings = [('entropy', 'Entropy (nats)', 'Uncertainty in the full vocabulary'),
                ('top1', 'Probability / fraction', 'Confidence and observed accuracy'),
                ('rms', 'RMS residual norm (log scale)', 'Residual-stream magnitude'),
                ('js_final', 'JS divergence (nats)', 'Distance to the final distribution')]
    for ax, (key, ylabel, title) in zip(axes.flat, settings):
        mean, lo, hi = c[key]
        ax.plot(x, mean, color=COLORS[0], label='Top-token probability' if key == 'top1' else None)
        ax.fill_between(x, lo, hi, color=COLORS[0], alpha=.15)
        ax.set(xlabel='Layers completed', ylabel=ylabel, title=title, xlim=(0,L))
        if key == 'rms':
            ax.set_yscale('log')
        if key == 'top1':
            ax.plot(x, c['accuracy'][0], color=COLORS[1], label='Next-token accuracy')
            ax.plot(x, c['agreement'][0], color=COLORS[2], ls='--', label='Agreement with final choice')
            ax.set_ylim(0, 1)
            ax.legend()
    ax = axes[1, 1]
    for j, token in enumerate(z['example_tokens']):
        ax.plot(x, z['example_prob'][:, j], label=repr(str(token)))
    ax.set(title='One fixed context: candidate token probabilities', xlabel='Layers completed', ylabel='Probability', ylim=(0,1))
    ax.legend(title='Final top 5 + observed token', fontsize=9)
    ax = axes[1, 2]
    within = [corr(np.log(z['rms'][i]), z['certainty'][i]) for i in range(L+1)]
    ax.plot(x, within, color=COLORS[0])
    ax.axhline(0, color='0.5', lw=1)
    ax.set(title='Norm–certainty association at each layer', xlabel='Layers completed', ylabel='Pearson r across sampled positions', ylim=(-1,1))
    fig.supxlabel('Bands: 95% text-bootstrap intervals. All distributions use the frozen final norm + output head, temperature 1.', fontsize=11)
    save(fig, out)


# ---------------------------------------------------------------------------
# Emergence of certainty, norm phases and depth
# ---------------------------------------------------------------------------

def crossing(y, level, start=0, rising=True):
    """Fractional layer where y first reaches `level` at or after `start` (linear interpolation)."""
    for i in range(max(start, 1), len(y)):
        hit = y[i] >= level if rising else y[i] <= level
        if hit:
            prev = y[i - 1]
            span = y[i] - prev
            return float(i - 1 + ((level - prev) / span if span != 0 else 1.0))
    return float(len(y) - 1)


def emergence(m):
    """Depth markers of the emergence of the prediction, from the text-averaged curves.

    - accuracy: the observed next token becomes the lens's top token at half the final rate;
    - convergence: the Jensen-Shannon divergence to the final distribution has fallen to half its value at block 1
      (layer 0 is skipped: with a tied output head it reads back the current token);
    - norm: half of the log-growth of the RMS norm from block 1 to the final boundary is done.
    Entropy is not used as a marker: it is not monotone (copying at layer 0, a peak in the middle, and a rise
    again across the last block in most models).
    """
    c, L = m['curves'], m['num_layers']
    acc, ent, lr, js = c['accuracy'][0], c['entropy'][0], np.log(c['rms'][0]), c['js_final'][0]
    l_acc = crossing(acc, .5 * acc[-1], start=1)
    l_js = crossing(js, .5 * js[1], start=2, rising=False)
    p = 1 + int(np.argmax(ent[1:]))
    share = (lr - lr[1]) / (lr[-1] - lr[1])
    l_norm = crossing(share, .5, start=2)
    top1 = c['top1'][0]
    return dict(l_acc50=l_acc, s_acc50=l_acc / L, l_js50=l_js, s_js50=l_js / L, ent_peak_layer=p,
                s_ent_peak=p / L, l_norm50=l_norm, s_norm50=l_norm / L,
                last_dentropy=float(ent[-1] - ent[-2]), last_dtop1=float(top1[-1] - top1[-2]),
                last_daccuracy=float(acc[-1] - acc[-2]), tied_copy=bool(c['copy_rate'][0][0] > .5))


def phase_slopes(m, key, taus):
    """Least-squares slope of a curve against relative depth in each norm phase (blocks 2..L-1), per 10% of depth."""
    L = m['num_layers']
    y = m['curves'][key][0]
    t = np.arange(2, L)
    s, v = t / L, y[2:L]
    out = []
    for lo, hi in ((0, taus[0]), (taus[0], taus[1]), (taus[1], 1.0 + 1e-9)):
        sel = (s >= lo - 1e-9) & (s <= hi + 1e-9)
        out.append(float(np.polyfit(s[sel], v[sel], 1)[0] / 10) if sel.sum() >= 3 else float('nan'))
    return out


def add_emergence(models):
    from .collapse_report import norm_regimes
    for m in models:
        e = emergence(m)
        taus = norm_regimes(m['model_id'])
        e['tau1'], e['tau2'] = taus if taus else (float('nan'), float('nan'))
        if taus:
            e['acc_slopes'] = phase_slopes(m, 'accuracy', taus)
            e['ent_slopes'] = phase_slopes(m, 'entropy', taus)
            m['rms_log'] = (np.log(m['curves']['rms'][0]),)
        m['emergence'] = e
        m['summary'].update({k: v for k, v in e.items() if not isinstance(v, list)})
        if taus:
            for i, ph in enumerate(('early', 'middle', 'late')):
                m['summary'][f'acc_slope_{ph}'] = e['acc_slopes'][i]
                m['summary'][f'entropy_slope_{ph}'] = e['ent_slopes'][i]


def fam_colors(models):
    fams = list(dict.fromkeys(m['family'] for m in models))
    return {f: plt.get_cmap('tab10')(i) for i, f in enumerate(fams)}


def overlay_plot(models, out):
    """Per family: share of the norm growth and share of the final accuracy, on the same relative-depth axis."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), layout='constrained')
    fig.suptitle('Does certainty emerge where the norm grows?', fontsize=19, weight='bold')
    for ax, panel in zip(axes.flat, PANELS):
        members = [m for m in models if m['family'] in panel]
        for i, m in enumerate(members):
            L = m['num_layers']
            x = np.arange(L + 1) / L
            lr = np.log(m['curves']['rms'][0])
            share = 100 * (lr - lr[1]) / (lr[-1] - lr[1])
            acc = 100 * m['curves']['accuracy'][0] / m['curves']['accuracy'][0][-1]
            ax.plot(x[1:], share[1:], color=COLORS[i], ls='--', lw=1.6)
            ax.plot(x, acc, color=COLORS[i], lw=2.4, label=label(m))
        ax.set(title=' / '.join(panel), xlabel='Fraction of layers completed', ylabel='% of the final value',
               xlim=(0, 1), ylim=(-5, 120))
        ax.title.set_weight('bold')
        if members:
            ax.legend(loc='upper left', framealpha=.9, fontsize=8.5)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color='0.3', lw=2.4, label='next-token accuracy of the lens (% of the final accuracy)'),
                        Line2D([], [], color='0.3', lw=1.6, ls='--',
                               label='norm growth done (% of the log-growth from block 1 to the output)')],
               loc='outside lower center', ncol=2, fontsize=11)
    save(fig, out)


def emergence_plot(models, out):
    """Emergence depths against the start of the last norm phase (tau2/L)."""
    fc = fam_colors(models)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.3), layout='constrained')
    specs = [('s_acc50', 'Depth where the lens finds the right token\nat half the final rate'),
             ('s_js50', 'Depth where the distribution is half-way\nto its final shape (JS divergence halved)')]
    res = {}
    for ax, (key, ylab) in zip(axes, specs):
        xs, ys = [], []
        for m in models:
            e = m['emergence']
            if not np.isfinite(e['tau2']):
                continue
            xs.append(e['tau2'])
            ys.append(e[key])
            ax.scatter(e['tau2'], e[key], s=70, color=fc[m['family']], edgecolor='white', zorder=3)
            if m['family'] == 'GPT-2':
                ax.annotate(label(m), (e['tau2'], e[key]), fontsize=9, color='0.3', xytext=(5, 3),
                            textcoords='offset points')
        ax.plot([0, 1], [0, 1], color='0.5', ls=':', lw=1.2)
        r = corr(xs, ys)
        after = sum(y > x for x, y in zip(xs, ys))
        res[key] = (r, after, len(xs))
        ax.set(xlim=(.4, 1.0), ylim=(.4, 1.02), xlabel='Start of the last, fast norm phase τ2 / L (from stat/)',
               ylabel=ylab, title=f'r = {r:.2f}; after τ2 in {after}/{len(xs)} models')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', ls='', color=c, label=f) for f, c in fc.items()]
    handles.append(Line2D([], [], color='0.5', ls=':', label='same depth'))
    fig.legend(handles=handles, loc='outside right center', fontsize=10)
    fig.suptitle(f'Where the prediction forms, relative to the last norm phase (after it: '
                 f'{res["s_acc50"][1]}/{res["s_acc50"][2]} models for accuracy)', fontsize=16, weight='bold')
    save(fig, out)
    return res


def depth_test_plot(models, out):
    """Absolute emergence layer against total depth: fixed fraction of depth, or fixed distance from the end?"""
    fc = fam_colors(models)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.3), layout='constrained')
    res = {}
    for ax, (key, title) in zip(axes, [('l_acc50', 'Right token found at half the final rate'),
                                       ('l_js50', 'Distribution half-way to its final shape')]):
        Ls = np.array([m['num_layers'] for m in models], float)
        ls = np.array([m['emergence'][key] for m in models], float)
        a = float((ls * Ls).sum() / (Ls ** 2).sum())
        k = float(np.mean(Ls - ls))
        rms_frac = float(np.sqrt(np.mean((ls - a * Ls) ** 2)))
        rms_dist = float(np.sqrt(np.mean((ls - (Ls - k)) ** 2)))
        res[key] = dict(fraction=a, distance=k, rms_fraction=rms_frac, rms_distance=rms_dist)
        for m, L_, l_ in zip(models, Ls, ls):
            ax.scatter(L_, l_, s=70, color=fc[m['family']], edgecolor='white', zorder=3)
        g = np.linspace(10, 50, 50)
        ax.plot(g, a * g, color='#0072B2', lw=1.8, label=f'fixed fraction: layer = {a:.2f}·L  (error {rms_frac:.1f} layers)')
        ax.plot(g, g - k, color='#D55E00', lw=1.8, ls='--',
                label=f'fixed distance: layer = L − {k:.1f}  (error {rms_dist:.1f} layers)')
        ax.plot(g, g, color='0.6', lw=1, ls=':', label='layer = L (the output)')
        ax.set(xlabel='Total depth L (layers)', ylabel='Layer where it happens', title=title, xlim=(10, 50), ylim=(0, 50))
        ax.legend(loc='upper left', fontsize=9.5)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=c, marker='o', ls='', label=f) for f, c in fc.items()],
               loc='outside right center', fontsize=10)
    fig.suptitle('Depth: does certainty emerge at a fixed fraction of the depth, or a fixed number of layers before the end?',
                 fontsize=15, weight='bold')
    fig.supxlabel('One dot per model (colour = family). Errors: root-mean-square distance of the 20 dots to each line. '
                  'Families differ in width, data and tokenizer as well as depth.', fontsize=10)
    save(fig, out)
    return res


def final_block_plot(models, out):
    fig, ax = plt.subplots(figsize=(10, max(6, .36 * len(models) + 1.5)), layout='constrained')
    y = np.arange(len(models))
    dt = [100 * m['emergence']['last_dtop1'] for m in models]
    da = [100 * m['emergence']['last_daccuracy'] for m in models]
    ax.barh(y - .18, dt, height=.34, color='#E69F00', label='top-token probability (confidence)')
    ax.barh(y + .18, da, height=.34, color='#0072B2', label='next-token accuracy')
    ax.axvline(0, color='0.3', lw=1)
    ax.set_yticks(y, [label(m) for m in models])
    ax.invert_yaxis()
    ax.set_xlabel('change across the last block (percentage points)')
    ax.legend(loc='lower right')
    down = sum(v < 0 for v in dt)
    up = sum(v >= 0 for v in da)
    ax.set_title(f'The last block: confidence falls in {down}/{len(models)} models, accuracy is kept or rises in '
                 f'{up}/{len(models)}', fontsize=13, weight='bold')
    save(fig, out)


def phase_plot(models, out):
    fc = fam_colors(models)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    ph = ['early\n(before τ1)', 'middle\n(τ1 → τ2)', 'late\n(after τ2)']
    for ax, (key, ylab, scale) in zip(axes, [('acc_slopes', 'gain in next-token accuracy\n(percentage points per 10% of depth)', 100),
                                             ('ent_slopes', 'change of entropy\n(nats per 10% of depth; < 0 = more certain)', 1)]):
        rows = []
        for j, m in enumerate(models):
            v = m['emergence'].get(key)
            if v is None:
                continue
            v = np.array(v) * scale
            rows.append(v)
            off = (j - len(models) / 2) * .01
            ax.plot(np.arange(3) + off, v, '-o', color=fc[m['family']], lw=1, ms=4, alpha=.75)
        ax.plot(np.arange(3), np.nanmedian(np.array(rows), 0), color='black', lw=3, label='median over models')
        ax.axhline(0, color='0.5', lw=1)
        ax.set_xticks(range(3), ph)
        ax.set(xlim=(-.3, 2.3), ylabel=ylab)
        ax.legend(loc='best')
    ok = [m['emergence'] for m in models if 'acc_slopes' in m['emergence']]
    a_late = sum(e['acc_slopes'][2] > e['acc_slopes'][1] for e in ok)
    h_late = sum(e['ent_slopes'][2] < e['ent_slopes'][1] for e in ok)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=c, marker='o', label=f) for f, c in fc.items()],
               loc='outside right center', fontsize=10)
    axes[0].set_title(f'Accuracy: rises faster in the late phase\nthan in the middle one in {a_late}/{len(ok)} models')
    axes[1].set_title(f'Entropy: falls faster in the late phase\nthan in the middle one in {h_late}/{len(ok)} models')
    fig.suptitle('Certainty across the three phases of norm growth', fontsize=17, weight='bold')
    fig.supxlabel('Phases from the three-regime fit of the median norm (stat/). Slope of a straight line through the curve '
                  'in each phase, blocks 2 to L−1. One line per model (colour = family).', fontsize=10)
    save(fig, out)


def write_csv(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True, type=Path)
    p.add_argument('--out', type=Path, default=REPO_ROOT/'certainty')
    args = p.parse_args(argv)
    run_manifest = read_json(args.run_dir/'run_manifest.json')
    if run_manifest.get('kind') != 'certainty' or run_manifest.get('status') != 'complete':
        raise ValueError('The report requires a complete certainty run; inspect run_manifest.json for failures')
    models = load_models(args.run_dir)
    if not models:
        raise ValueError('No complete certainty models in this run')
    if set(run_manifest['models']) != {m['model_id'] for m in models}:
        raise ValueError('Complete model results do not match the requested model inventory')
    # Prevent an accidental cross-corpus/protocol comparison.
    signatures = {(m['protocol'], m['corpus_sha256'], m['positions_per_text'], m['n_sequences'],
                   m['config']['max_length'], m['config']['seed']) for m in models}
    if len(signatures) != 1:
        raise ValueError('Incompatible corpus, sampling or protocol among models')
    args.out.mkdir(parents=True, exist_ok=True)
    figs = args.out/'figures'
    figs.mkdir(exist_ok=True)
    style()
    rows = [summarize(m) for m in models]
    add_emergence(models)
    write_csv(args.out/'summary.csv', [m['summary'] for m in models])
    audits = [audit_reference_norms(m, args.run_dir.parent) for m in models]
    write_csv(args.out/'norm_alignment.csv', audits)
    curves = []
    for m in models:
        for layer in range(m['num_layers']+1):
            row = dict(model=m['model_id'], layer=layer, relative_depth=layer/m['num_layers'])
            for key in METRICS:
                for suffix, values in zip(('', '_lo', '_hi'), m['curves'][key]):
                    row[key+suffix] = values[layer]
            curves.append(row)
    write_csv(args.out/'curves.csv', curves)
    family_plot(models, 'top1', 'Mean top-token probability', 'When does the next-token distribution become confident?', figs/'confidence_by_family', (0,1))
    family_plot(models, 'entropy', 'Entropy (nats)', 'How much sampling uncertainty remains?', figs/'entropy_by_family')
    family_plot(models, 'js_final', 'JS divergence (nats)', 'When does the distribution resemble the final prediction?', figs/'convergence_by_family', (0,np.log(2)))
    family_plot(models, 'copy_rate', 'Fraction predicting the current token', 'Early confidence can be copying, rather than next-token prediction', figs/'copying_by_family', (0,1))
    family_plot(models, 'stable_fraction', 'Fraction with a permanently stable top token', 'When is the final token choice settled?', figs/'stabilization_by_family', (0,1))
    correlation_plot(models, figs/'norm_certainty_correlations')
    distribution_plot(models, figs/'probability_mass')
    overlay_plot(models, figs/'certainty_and_norm')
    phase_plot(models, figs/'certainty_by_norm_phase')
    emerg = emergence_plot(models, figs/'emergence_vs_norm_phase')
    depth = depth_test_plot(models, figs/'emergence_depth')
    final_block_plot(models, figs/'last_block')
    for m in models:
        individual(m, figs/safe_model_dirname(m['model_id']))
    for stale in figs.glob('depth_comparison.*'):
        stale.unlink()
    report(models, args.run_dir, args.out, emerg, depth)
    write_json(args.out/'report_manifest.json', dict(
        run_dir=str(args.run_dir.resolve()), generated_at=now_iso(), code=code_state(),
        models=[m['model_id'] for m in models], bootstrap_draws=500, bootstrap_seed=2107,
        bootstrap_unit='whole text', curve_weighting='equal text',
        correlations='sampled positions; refit layer/token centering in each bootstrap draw',
        corpus_sha256=models[0]['corpus_sha256'], protocol=models[0]['protocol']))
    print(f'Wrote {len(models)} model reports and PNG/PDF plots to {args.out}')
    return 0


def _rng(vals, fmt='{:.2f}'):
    vals = [v for v in vals if np.isfinite(v)]
    lo, hi = min(vals), max(vals)
    a, b = fmt.format(lo), fmt.format(hi)
    return a if a == b else f'{a}–{b}' if lo >= 0 else f'{a} to {b}'


def report(models, run, out, emerg, depth):
    S = [m['summary'] for m in models]
    E = [m['emergence'] for m in models]
    n = len(models)
    med = lambda v: float(np.median(v))  # noqa: E731
    tied = [m for m in models if m['emergence']['tied_copy']]
    untied = [m for m in models if not m['emergence']['tied_copy']]
    gpt = [m for m in models if m['family'] == 'GPT-2']
    late_acc = sum(e['acc_slopes'][2] > e['acc_slopes'][1] for e in E if 'acc_slopes' in e)
    late_ent = sum(e['ent_slopes'][2] < e['ent_slopes'][1] for e in E if 'ent_slopes' in e)
    n_ph = sum('acc_slopes' in e for e in E)
    acc_after = [m for m in models if m['emergence']['s_acc50'] > m['emergence']['tau2']]
    acc_before = [m for m in models if m['emergence']['s_acc50'] <= m['emergence']['tau2']]
    conf_down = sum(e['last_dtop1'] < 0 for e in E)
    acc_up = sum(e['last_daccuracy'] >= 0 for e in E)
    ent_up = sum(e['last_dentropy'] > 0 for e in E)
    pos = sum(s['within_layer_lo'] > 0 for s in S)
    neg = sum(s['within_layer_hi'] < 0 for s in S)
    mid = []
    for m in models:
        L = m['num_layers']
        mid.append(m['curves']['top20'][0][L // 2])
    late20 = [m['curves']['top20'][0][m['num_layers'] - 1] for m in models]
    stable = [s['median_stable_depth'] for s in S]
    da, dj = depth['l_acc50'], depth['l_js50']
    gl = [(m['num_layers'], m['emergence']['l_acc50']) for m in gpt]
    grey = [label(m) for m, v in zip(models, mid) if v < .5]
    others = [m for m in models if m['family'] != 'GPT-2']
    peak_early = sum(int(np.argmax(m['curves']['entropy'][0][1:m['num_layers']])) + 1 <= .6 * m['num_layers']
                     for m in models)
    lines = [
        '# Certainty: how the next-token distribution forms through depth', '',
        f'The earlier pages measured the residual stream itself: its norm ([stat/](../stat/README.md)), its geometry '
        f'([collapse/](../collapse/README.md)) and its gradients ([backward/](../backward/README.md)). This page asks '
        f'**what the model would predict if it stopped at each layer**, and **when it becomes certain**. It covers all '
        f'{n} models, on the same 64 WikiText texts, at {models[0]["positions_per_text"]} randomly chosen positions per '
        f'text ({sum(s["positions"] for s in S) // n} positions per model).', '',
        '**The tool is the logit lens.** At every block boundary, the model\'s own final normalisation and output layer '
        'are applied to the token vector. This turns the vector into a full probability distribution over the vocabulary '
        '(temperature 1, nothing truncated), as if the remaining blocks were skipped. At the last boundary it is exactly '
        'the model\'s real output; this was checked on every position.', '',
        '> ### Main findings', '>',
        f'> 1. **The right answer appears late.** The lens finds the observed next token at half the final rate only at '
        f'{_rng([e["s_acc50"] for e in E], "{:.0%}")} of the depth (median {med([e["s_acc50"] for e in E]):.0%}). The '
        f'distribution is half-way to its final shape at {_rng([e["s_js50"] for e in E], "{:.0%}")}.',
        f'> 2. **It forms during the last, fast phase of norm growth.** Accuracy rises faster in that phase than in the '
        f'middle one in {late_acc} of {n_ph} models. The half-way point comes after the start of that phase in '
        f'{len(acc_after)} of {n} models; the exceptions are {", ".join(label(m) for m in acc_before)}, where the '
        'prediction builds up through the middle of the network.',
        f'> 3. **Certainty is not monotone in depth.**',
        f'>    - **Layer 0 copies.** In the {len(tied)} models whose output layer is the transposed input embedding, '
        'layer 0 just reads back the current token with near-certainty.',
        '>    - **The middle is uncertain.** The middle layers spread the probability widely.',
        f'>    - **The last block hedges.** It lowers the confidence in the top token in {conf_down} of {n} models '
        f'while keeping or raising accuracy in {acc_up} of {n}: it turns down an over-confident prediction.',
        f'> 4. **A token\'s norm does not tell how certain its prediction is.** Within a layer, the correlation between '
        f'norm and certainty is weak and its sign is inconsistent: clearly positive in {pos} models, clearly negative '
        f'in {neg}. Norm and certainty are linked through *depth*: both change most in the last phase. They are not '
        'linked token by token.',
        f'> 5. **Depth.** In GPT-2, the only family spanning a wide range of depths (12 to 48 layers), the right '
        'answer appears at a roughly fixed *fraction* of the depth, not at a fixed number of layers before the end. '
        'In the other families, the depths are too close together to tell the two apart.', '',
        '## Contents', '',
        '1. [How the distribution concentrates](#1-how-the-distribution-concentrates)',
        '2. [Confidence, uncertainty and the right answer](#2-confidence-uncertainty-and-the-right-answer)',
        '3. [Certainty and norm on the same axis](#3-certainty-and-norm-on-the-same-axis)',
        '4. [The three norm phases](#4-the-three-norm-phases)',
        '5. [When, relative to the norm phases?](#5-when-relative-to-the-norm-phases)',
        '6. [Depth](#6-depth)',
        '7. [The last block](#7-the-last-block)',
        '8. [Token by token: does a larger norm mean more certainty?](#8-token-by-token-does-a-larger-norm-mean-more-certainty)',
        '9. [Model by model](#9-model-by-model)', '',
        '## The quantities, in plain words', '',
        '| Name | Definition | Meaning |', '|---|---|---|',
        '| top-token probability | largest probability of the lens distribution | how confident the lens is (whatever it predicts) |',
        '| entropy | −Σ p log p over the vocabulary, in nats | how many tokens remain plausible: e^entropy is an effective number of candidates |',
        '| accuracy | share of positions where the lens\'s top token is the token that actually comes next | whether the lens predicts the **right** token |',
        '| JS divergence to the final | Jensen–Shannon divergence between the lens distribution and the model\'s output (0 to ln 2 ≈ 0.69) | how close the prediction is to the final one |',
        '| copying | share of positions where the top token is the *current* token | a trivial "prediction" of the input |',
        '| norm | RMS of the token vector at that boundary, same positions | as in the other pages |', '',
        '## 1. How the distribution concentrates', '',
        '![Probability mass](figures/probability_mass.png)', '',
        '**How to read it.**', '',
        '- **One panel per model.** The x-axis is the depth.',
        '- **The coloured bands stack the probability mass of the most likely tokens.** Dark blue is the single most '
        'likely token, light blue ranks 2–5, orange ranks 6–20, and grey all the rest of the vocabulary.',
        '- **Ranks are recomputed at every layer,** so the identity of the top token can change along the way.',
        '- **Reading it.** Mostly grey means the prediction is spread over thousands of tokens. A thick dark band means '
        'one token dominates.', '',
        '**What we see.**', '',
        f'- **The left edge is copying.** In the {len(tied)} models with a tied output layer, layer 0 puts nearly all '
        'the mass on one token: the current token, read back (section 2).',
        f'- **The middle is diffuse.** At mid-depth the 20 most likely tokens hold {_rng(mid, "{:.0%}")} of the mass. '
        f'In {len(grey)} models it is under half ({", ".join(grey)}): the middle layers are not yet '
        'expressed in the output vocabulary.',
        f'- **The mass concentrates in the last part of the network.** Before the last block the top 20 tokens hold '
        f'{_rng(late20, "{:.0%}")}.',
        '- **The last block spreads the mass again a little** (the step down at the right edge; section 7).', '',
        '## 2. Confidence, uncertainty and the right answer', '',
        '![Confidence](figures/confidence_by_family.png)', '',
        '![Entropy](figures/entropy_by_family.png)', '',
        '![Convergence](figures/convergence_by_family.png)', '',
        '![Copying control](figures/copying_by_family.png)', '',
        '**How to read them.**', '',
        '- **Panels and lines.** One panel per family and one line per model. The shaded band is a 95% interval from '
        'resampling whole texts.',
        '- **Confidence:** the mean top-token probability.',
        '- **Entropy:** in nats. 0 means one certain token; ln(vocabulary size), about 11 to 12, would be uniform.',
        '- **Convergence:** the JS divergence to the final output. It is 0 at the last layer by construction.',
        '- **Copying:** the share of positions where the lens predicts the current token instead of the next one.', '',
        '**What we see.**', '',
        f'- **Layer 0 is copying, not knowledge.** In {len(tied)} models the output layer is the transposed input '
        'embedding, so at layer 0 the lens reads back the current token: low entropy, high "confidence", high copying '
        f'rate, and almost no correct next-token predictions. The {len(untied)} models with a separate output layer '
        f'({", ".join(label(m) for m in untied)}) start instead with high entropy.',
        f'- **The middle of the network is uncertain.** Leaving out layer 0 and the last block, entropy is highest in '
        f'the first 60% of the depth in {peak_early} of {n} models, and the confidence is lowest there.',
        f'- **Then the prediction forms.** Entropy falls and confidence rises, mostly in the last third. The JS '
        f'divergence stays near its maximum for most of the depth and is halved only at '
        f'{_rng([e["s_js50"] for e in E], "{:.0%}")} of the depth.',
        '- **The last block raises entropy again** (the hook at the right end of the entropy curves; section 7).', '',
        '## 3. Certainty and norm on the same axis', '',
        '![Overlay](figures/certainty_and_norm.png)', '',
        '**How to read it.**', '',
        '- **Two curves per model,** same colour.',
        '- **Solid:** the accuracy of the lens, as a percentage of the model\'s final accuracy. 50% means the lens '
        'already finds the right token half as often as the full model.',
        '- **Dashed:** the share of the norm growth already done, on a log scale from block 1 to the output.',
        '- **Same x-axis for both,** so a solid curve to the right of the dashed one means the right answer comes '
        'after most of the norm growth.', '',
        '**What we see.**', '',
        f'- **The norm grows steadily; the right answer arrives late.** Half of the norm growth is done at '
        f'{_rng([e["s_norm50"] for e in E], "{:.0%}")} of the depth, but half of the accuracy only at '
        f'{_rng([e["s_acc50"] for e in E], "{:.0%}")}.',
        '- **Accuracy stays near zero for a long time,** then rises steeply, while the norm is in its last, fast phase.',
        '- **GPT-2 is the exception.** Its accuracy rises earlier and more gradually.', '',
        '## 4. The three norm phases', '',
        '![Phases](figures/certainty_by_norm_phase.png)', '',
        '**How to read it.**', '',
        '- **The phases.** [stat/](../stat/README.md) splits each model\'s norm growth into three phases: early (fast), '
        'middle (slow) and late (fast).',
        '- **What is plotted.** In each phase, we fit a straight line to the accuracy (left) and to the entropy (right), '
        'and plot its slope per 10% of the depth.',
        '- **Lines.** One line per model; black is the median.', '',
        '**What we see.**', '',
        f'- **Accuracy is gained in the late phase.** Its slope there is larger than in the middle phase in {late_acc} '
        f'of {n_ph} models (median {med([100 * e["acc_slopes"][2] for e in E if "acc_slopes" in e]):.1f} points per '
        f'10% of depth, against {med([100 * e["acc_slopes"][1] for e in E if "acc_slopes" in e]):.1f} in the middle).',
        f'- **Entropy gives a mixed picture.** It falls faster in the late phase than in the middle in only {late_ent} '
        f'of {n_ph}. Some models are already fairly concentrated in the middle (SmolLM2), and in GPT-2 entropy rises '
        'again in the late layers.', '',
        '## 5. When, relative to the norm phases?', '',
        '![Emergence](figures/emergence_vs_norm_phase.png)', '',
        '**How to read it.**', '',
        '- **One dot per model.**',
        '- **x:** where the last fast norm phase starts (τ2/L, from [stat/](../stat/README.md)).',
        '- **y:** the depth where the right answer reaches half its final rate (left), or where the distribution is '
        'half-way to its final shape (right).',
        '- **Above the dotted diagonal** means after the start of the last norm phase.', '',
        '**What we see.**', '',
        f'- **Most dots are above the diagonal:** {emerg["s_acc50"][1]} of {emerg["s_acc50"][2]} (accuracy) and '
        f'{emerg["s_js50"][1]} of {emerg["s_js50"][2]} (convergence). The prediction forms during the last norm phase.',
        f'- **The exceptions are GPT-2 models:** {", ".join(label(m) for m in models if m["emergence"]["s_acc50"] <= m["emergence"]["tau2"])} '
        f'for accuracy, and {", ".join(label(m) for m in models if m["emergence"]["s_js50"] <= m["emergence"]["tau2"])} for '
        f'convergence. GPT-2\'s last norm phase starts very late ({_rng([m["emergence"]["tau2"] for m in gpt], "{:.0%}")} of '
        'the depth), after its prediction has mostly formed.',
        f'- **The across-model correlation is negative** (r = {emerg["s_acc50"][0]:.2f}), but only because of the GPT-2 '
        f'family. In the other families, the half-way point sits at '
        f'{_rng([m["emergence"]["s_acc50"] for m in others], "{:.0%}")} of the depth, whatever τ2.', '',
        '## 6. Depth', '',
        '![Depth](figures/emergence_depth.png)', '',
        '**How to read it.**', '',
        '- **x** is the number of layers L; **y** is the layer where the right answer reaches half its rate (left) or '
        'where the distribution is half-way to its final shape (right).',
        '- **Blue line:** emergence at a fixed *fraction* of the depth.',
        '- **Dashed orange line:** emergence at a fixed *number of layers before the end*.',
        '- **The legend** gives each line\'s typical error, in layers.', '',
        '**What we see.**', '',
        f'- **Over all models, the fixed fraction fits a little better.** Its error is {da["rms_fraction"]:.1f} '
        f'layers against {da["rms_distance"]:.1f} for accuracy, and {dj["rms_fraction"]:.1f} against '
        f'{dj["rms_distance"]:.1f} for convergence.',
        f'- **The difference comes from GPT-2,** the only family that spans 12 to 48 layers. There the right answer '
        f'appears at layer {", ".join(f"{l:.0f}" for _, l in gl)} for L = {", ".join(str(L) for L, _ in gl)}: a nearly '
        f'constant fraction, while the distance to the end grows from {gl[0][0] - gl[0][1]:.0f} to '
        f'{gl[-1][0] - gl[-1][1]:.0f} layers.',
        '- **The other families can\'t tell the two lines apart.** They span only 24 to 36 layers, and both lines fit '
        'them equally well.', '',
        '## 7. The last block', '',
        '![Last block](figures/last_block.png)', '',
        '**How to read it.** For each model, the change of the confidence (orange) and of the accuracy (blue) across '
        'the last block, in percentage points.', '',
        '**What we see.**', '',
        f'- **Less confident, not less accurate.** The last block lowers the confidence in {conf_down} of {n} models (by '
        f'{_rng([-100 * e["last_dtop1"] for e in E if e["last_dtop1"] < 0], "{:.0f}")} points) and keeps or raises the '
        f'accuracy in {acc_up} of {n}. Entropy rises across it in {ent_up} of {n}.',
        '- **The prediction is kept but hedged.** The last block keeps or improves the right answer and spreads '
        'probability onto the alternatives. Models are known to have components that regulate the confidence of the output, such as '
        '"entropy neurons" in the last layer (Stolfo et al., 2024, *Confidence Regulation Neurons in Language '
        'Models*). This measurement is consistent with that picture.',
        '- **Caveat.** The lens before the last block is not what the model actually outputs: it applies the final '
        'norm to a vector the model never sends to it. "Confidence before the last block" is a property of the lens.', '',
        '## 8. Token by token: does a larger norm mean more certainty?', '',
        '![Norm correlations](figures/norm_certainty_correlations.png)', '',
        '![Stable choices](figures/stabilization_by_family.png)', '',
        '**How to read it.**', '',
        '- **Each row is a model; each dot is a correlation** between log(norm) and certainty (1 − entropy/log V) '
        'over the sampled positions, with a 95% interval from resampling whole texts.',
        '- **The four panels remove more and more of the depth effect,** from left to right:',
        '  - all layers pooled;',
        '  - within each layer;',
        '  - within layer and after removing each token\'s mean;',
        '  - changes from one layer to the next.',
        '- **The second figure** shows the share of positions whose top token no longer changes until the output.', '',
        '**What we see.**', '',
        '- **Pooled over layers,** the correlation mostly reflects that both quantities change with depth.',
        f'- **Within a layer, it is small and of both signs:** clearly positive in {pos} models, clearly negative in '
        f'{neg}, ranging over {_rng([s["within_layer"] for s in S])}. Among tokens at the same depth, a larger norm does '
        'not mean a more certain prediction.',
        f'- **The final choice is settled very late.** The median position keeps changing its top token until '
        f'{_rng(stable, "{:.0%}")} of the depth. For some models the last block still changes the top token of more '
        'than half of the positions (a stable layer of 100%).', '',
        '## 9. Model by model', '',
        'Each model has a six-panel sheet:', '',
        '- entropy;',
        '- confidence, accuracy and agreement with the final choice;',
        '- the norm;',
        '- the JS divergence to the final distribution;',
        '- one example context, following the final top 5 candidates and the observed token;',
        '- the within-layer norm–certainty correlation at every layer.', '',
        '| Model | L | Right token at half rate | Half-way to final | Last norm phase from | Entropy before → after last block | Confidence (top-1) at the output | Accuracy at the output | Within-layer r |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in models:
        s, e, c = m['summary'], m['emergence'], m['curves']
        lines.append(f'| [{label(m)}](figures/{safe_model_dirname(m["model_id"])}.png) | {s["layers"]} | '
                     f'{e["s_acc50"]:.0%} | {e["s_js50"]:.0%} | {e["tau2"]:.0%} | '
                     f'{c["entropy"][0][-2]:.2f} → {c["entropy"][0][-1]:.2f} | {s["final_top1"]:.0%} | '
                     f'{s["final_accuracy"]:.0%} | {s["within_layer"]:.2f} |')
    lines += ['', '\\* bfloat16 models.', '',
              '## Measurement and caveats', '',
              '- **Boundaries.** Layer 0 is the input of the first block; layer L is the input of the final normalisation, '
              'whose lens equals the model\'s output (maximum logit error '
              f'{max(m["final_logit_max_abs_error"] for m in models):.2g}).',
              '- **Distributions.** Every intermediate distribution is softmax(output_head(final_norm(x))) with the '
              'frozen final norm (gains, bias, epsilon), at temperature 1, without top-k or top-p. These are exact '
              'distributions at the sampled contexts, not sampled tokens.',
              '- **Positions.** They are drawn uniformly without replacement from positions 1 to T−2 (seed = config seed '
              '+ text index), and are the same at every layer. Prefixes are the real texts (teacher forcing), with up '
              'to 512 tokens of context.',
              '- **The logit lens is a diagnostic, not the model\'s belief.** Intermediate vectors are not trained to be '
              'read by the output layer, so early layers can carry information the lens cannot see. A trained "tuned '
              'lens" reads them better (Belrose et al., 2023, *Eliciting Latent Predictions from Transformers with '
              'the Tuned Lens*). Early-layer numbers are therefore lower bounds on what the model "knows".',
              '- **Intervals.** Curves weight every text equally. Intervals come from 500 resamples of whole texts '
              '(seed 2107) and are descriptive.',
              '- **Norms.** The norms are those of the same positions. `norm_alignment.csv` checks them against the '
              'forward runs of the other pages (relative error < 1e-5 for every model).',
              '- **bfloat16.** The bfloat16 models (\\*) passed the forward-norm validation on float32 proxies. The '
              'certainty measures were not separately validated.',
              '- **Not comparable across families.** Models differ in tokenizer, width, data and training as well as '
              'depth. Entropies and accuracies are per token of each model\'s own tokenizer.', '',
              '## Reproduce', '', '```bash',
              '.venv/bin/prenorm-certainty --all-local                    # all 20 models, one fresh process each',
              f'.venv/bin/prenorm-certainty-report --run-dir {run}',
              '.venv/bin/prenorm-certainty --config configs/ref_gpt2.yaml --corpus code   # one profile, another corpus',
              '```', '',
              'Raw run (local, not versioned): each model has `certainty.npz` (every metric at every boundary and '
              'position), `samples.jsonl` (the exact positions), `manifest.json` and `sites.json`. Tables: '
              '`summary.csv` (one row per model, including the emergence depths and phase slopes), `curves.csv` (every '
              'plotted curve with its interval) and `norm_alignment.csv`.', '']
    (out/'README.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    raise SystemExit(main())
