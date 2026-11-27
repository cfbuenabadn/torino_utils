"""
torino_plots — isoform structures and per-tissue loadings for one gene.

Two plots, from files on disk:

    plot_isoform_structures(bed)
        every pattern (or component) of a gene stacked on one coordinate axis,
        with isoform-specific exons flagged.
        input: a patterns BED, e.g. SRSF3.patterns.bed.gz

    plot_loadings_by_tissue(loadings, samples, colors)
        median and 10-90 % loading per tissue, ONE ROW PER factor, each in its
        own colour (tab10 by default).
        inputs: an EL table (SRSF3.EL.tab.gz or SRSF3.pattern_EL.tab.gz),
                a samples table (sample -> tissue),
                a tissue -> HEX colour table.

Every argument that names a file also accepts an already-loaded object, so the
functions compose in a notebook without going back to disk.
"""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

EXON_NAVY = '#15316b'
EXON_RED = '#c3272b'

__all__ = ['read_patterns_bed', 'read_loadings', 'read_samples',
           'read_tissue_colors', 'exon_table', 'unique_exons',
           'plot_isoform_structures', 'plot_loadings_by_tissue']


# ===========================================================================
# Inputs
# ===========================================================================

def read_patterns_bed(path, id_column='pattern_id'):
    """
    A patterns BED, or an in-memory exon table, -> exon table.

    The file has one row per exon with columns
    chrom start end gene_id pattern_id strand components exon_id.
    `id_column` chooses what counts as one isoform: 'pattern_id' (default) or
    'components' to collapse patterns onto their component.

    Accepts the `coverage_patterns` frame from process_patterns directly.
    `pattern_id` is the identifier throughout; a `transcript_id` column, which
    that object still carries from the component it was built from, is dropped
    so it cannot be mistaken for the structure id.
    """
    if isinstance(path, pd.DataFrame):
        df = path.copy()
    else:
        df = pd.read_csv(path, sep='\t')

    if id_column != 'pattern_id' and id_column in df.columns:
        df = df.drop(columns=[c for c in ('pattern_id',) if c in df.columns])
        df = df.rename(columns={id_column: 'pattern_id'})
    if 'pattern_id' not in df.columns:
        raise KeyError(f'no {id_column!r} or \'pattern_id\' column; found '
                       f'{list(df.columns)}')
    df = df.drop(columns=[c for c in ('transcript_id',) if c in df.columns])

    df['start'] = df['start'].astype(int)
    df['end'] = df['end'].astype(int)
    return df


def read_loadings(path):
    """
    An EL table -> samples x factors.

    The file is '#Chr start end pid gid strand' followed by one column per
    sample; the metadata columns are dropped by NAME and the rest transposed,
    so rows are samples.  Slicing them off by position instead silently turned
    'gid' and 'strand' into two extra 'samples'.

    An in-memory frame is accepted in either orientation.  `EL` and
    `patterns_EL` from process_patterns have the SAME layout as the file --
    isoform rows, metadata columns, then samples -- so they are detected by
    their 'pid' column and transposed; a frame that is already samples x
    factors is passed through untouched.
    """
    META = {'#chr', 'chr', 'chrom', 'start', 'end', 'gid', 'gene', 'gene_id',
            'strand', 'pid', 'score', 'name'}

    if isinstance(path, pd.DataFrame):
        df = path
        if 'pid' not in {str(c).lower() for c in df.columns}:
            return df.apply(pd.to_numeric, errors='coerce')   # samples x factors
    else:
        df = pd.read_csv(path, sep='\t')

    pid = next((c for c in df.columns if str(c).lower() == 'pid'), df.columns[3])
    keep = [c for c in df.columns if str(c).lower() not in META]
    out = df.set_index(pid)[keep].T
    out.index.name = 'sample'
    return out.apply(pd.to_numeric, errors='coerce')


def read_samples(path, sample_col='sample', tissue_col='tissue'):
    """A samples table -> Series mapping sample to tissue."""
    if isinstance(path, pd.Series):
        return path
    df = pd.read_csv(path, sep='\t')
    return pd.Series(df[tissue_col].values, index=df[sample_col].values,
                     name='tissue')


def read_tissue_colors(path):
    """A two-column tissue/colour table -> {tissue: hex}."""
    if isinstance(path, dict):
        return dict(path)
    df = pd.read_csv(path, sep='\t')
    return dict(zip(df.iloc[:, 0], df.iloc[:, 1]))


# ===========================================================================
# Isoform structures
# ===========================================================================

def exon_table(exons, isoforms=None):
    """{pattern_id: [(start, end), ...]} sorted by start."""
    out = {}
    for t, d in pd.DataFrame(exons).groupby('pattern_id'):
        d = d.sort_values('start')
        out[t] = [(int(a), int(b)) for a, b in zip(d.start, d.end)]
    if isoforms is not None:
        out = {t: out[t] for t in isoforms if t in out}
    return out


def _terminal_roles(n, strand):
    """Role of each exon index: 'first', 'last', 'single' or 'internal'.

    Indices are genomic (sorted by start), so on the minus strand the
    transcript's first exon is the last one in the list.
    """
    if n == 1:
        return ['single']
    roles = ['internal'] * n
    if strand in ('-', 'minus'):
        roles[0], roles[-1] = 'last', 'first'
    else:
        roles[0], roles[-1] = 'first', 'last'
    return roles


def _shared_terminal(a, b, role, strand, tol):
    """Do two terminal exons of the same role count as the same exon?"""
    (a0, a1), (b0, b1) = a, b
    plus = strand not in ('-', 'minus')
    if role == 'single':                       # both ends are transcript ends
        return abs(a0 - b0) <= tol and abs(a1 - b1) <= tol
    # which boundary faces the body of the transcript, and must match exactly
    inner_is_start = (role == 'last') if plus else (role == 'first')
    if inner_is_start:
        return a0 == b0 and abs(a1 - b1) <= tol
    return a1 == b1 and abs(a0 - b0) <= tol


def unique_exons(exons, strand='+', tol=200, isoforms=None):
    """{pattern_id: [bool per exon]} -- True where the exon is pattern-specific.

    A terminal exon is not called unique just because its outer end was
    trimmed differently, which is why `tol` applies only to the outward edge.
    """
    table = exon_table(exons, isoforms)
    roles = {t: _terminal_roles(len(v), strand) for t, v in table.items()}

    out = {}
    for t, exs in table.items():
        flags = []
        for i, ex in enumerate(exs):
            role = roles[t][i]
            shared = False
            for other, oexs in table.items():
                if other == t:
                    continue
                if role == 'internal':
                    shared = ex in oexs
                else:
                    shared = any(
                        _shared_terminal(ex, o, role, strand, tol)
                        for o, r in zip(oexs, roles[other]) if r == role)
                if shared:
                    break
            flags.append(not shared)
        out[t] = flags
    return out


def _genomic_ticks(lo, hi, max_ticks=5):
    """Tick positions (bp) and kb labels spanning [lo, hi]."""
    span = hi - lo
    for cand in (1, 2, 4, 5, 10, 20, 50, 100, 200, 500, 1000):
        if span / (cand * 1000) <= max_ticks:
            step_kb = cand
            break
    else:
        step_kb = 1000
    step = step_kb * 1000
    ticks = np.arange(int(np.ceil(lo / step)) * step, hi, step)
    return ticks, [f'{t / 1000:,.0f}' for t in ticks]


def _strip(ax):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_isoform_structures(bed, strand=None, isoforms=None, id_column='pattern_id',
                            tol=200, highlight=True, axes=None, fig=None,
                            figsize=None, width=6.0, row_h=0.34, xlim=None,
                            pad=1000, color=EXON_NAVY, highlight_color=EXON_RED,
                            labels=None, label_fontsize=6, exon_h=0.46,
                            intron_frac=0.13, chrom=None, xlabel=None,
                            axis=True, fontsize=6, flip_minus=True):
    """
    Stack every isoform of a gene on one shared coordinate axis.

    bed       -- path to a patterns BED, or an exon DataFrame
    strand    -- taken from the file when present
    highlight -- True to red-flag exons unique to their isoform, a
                 {transcript: [bool]} mapping to impose your own, or False
    flip_minus-- draw minus-strand genes 5'->3' (left to right)

    Returns {'fig', 'axes', 'isoforms', 'unique', 'xlim'}.
    """
    exons = read_patterns_bed(bed, id_column=id_column)
    if strand is None:
        strand = exons['strand'].iloc[0] if 'strand' in exons else '+'
    if chrom is None and 'chrom' in exons:
        chrom = exons['chrom'].iloc[0]

    table = exon_table(exons, isoforms)
    names = list(table)
    if not names:
        raise ValueError('no isoforms to plot')

    if highlight is True:
        uniq = unique_exons(exons, strand=strand, tol=tol, isoforms=names)
    elif highlight in (False, None):
        uniq = {t: [False] * len(v) for t, v in table.items()}
    else:
        uniq = highlight

    lo = min(s for v in table.values() for s, _ in v)
    hi = max(e for v in table.values() for _, e in v)
    if xlim is None:
        xlim = (lo - pad, hi + pad)
    flip = flip_minus and strand in ('-', 'minus')

    def tx(x):
        return xlim[1] - (x - xlim[0]) if flip else x

    n = len(names)
    if axes is None:
        fig = fig or plt.figure(figsize=figsize or (width, row_h * n + 0.7))
        left = 0.26 if labels is not False else 0.06
        bottom, top = (0.20 if axis else 0.04), 0.97
        band = (top - bottom) / n
        axes = [fig.add_axes([left, top - (i + 1) * band, 0.98 - left, band * 0.92])
                for i in range(n)]
    else:
        fig = fig or axes[0].figure

    for i, (t, ax_i) in enumerate(zip(names, axes)):
        exs, flags = table[t], uniq.get(t, [False] * len(table[t]))
        xs = [(tx(s), tx(e)) for s, e in exs]
        xs = [(min(a, b), max(a, b)) for a, b in xs]
        ax_i.fill_between([min(a for a, _ in xs), max(b for _, b in xs)],
                          [0.5 - intron_frac / 2] * 2, [0.5 + intron_frac / 2] * 2,
                          color=color, lw=0, zorder=2)
        for (a, b), uq in zip(xs, flags):
            ax_i.fill_between([a, b], [0.5 - exon_h / 2] * 2, [0.5 + exon_h / 2] * 2,
                              color=highlight_color if uq else color, lw=0, zorder=3)
        ax_i.set_xlim(*xlim)
        ax_i.set_ylim(0, 1)
        _strip(ax_i)
        name = (labels or {}).get(t, t) if isinstance(labels, dict) else (
            labels[i] if labels else t)
        if labels is not False:
            ax_i.text(-0.012, 0.5, str(name), transform=ax_i.transAxes,
                      ha='right', va='center', fontsize=label_fontsize)

    if axis:
        bot = axes[-1]
        ticks, labs = _genomic_ticks(xlim[0], xlim[1])
        bot.set_xticks([tx(t) for t in ticks])
        bot.set_xticklabels(labs, fontsize=fontsize)
        bot.spines['bottom'].set_visible(True)
        bot.tick_params(axis='x', labelsize=fontsize, length=1.8, width=0.4, pad=1.2)
        arrow = '   (5′→3′, minus strand)' if flip else ''
        bot.set_xlabel((xlabel or f'{chrom or "position"} (kb)') + arrow,
                       fontsize=fontsize)

    return {'fig': fig, 'axes': list(axes), 'isoforms': names,
            'unique': uniq, 'xlim': xlim}


# ===========================================================================
# Loadings by tissue
# ===========================================================================

class _Page:
    """mm -> figure-fraction helper, so the page grows with the tissue count."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 25.4, h / 25.4))
        self.fig.patch.set_facecolor('white')

    def rect(self, x, y, w, h):
        return [x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h]

    def ax(self, x, y, w, h, **kw):
        a = self.fig.add_axes(self.rect(x, y, w, h), **kw)
        a.spines[['top', 'right']].set_visible(False)
        return a

    def text(self, x, y, s, **kw):
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)



def _text_w(s, fontsize_pt):
    """Rough width of a string in mm — enough to size a margin before drawing."""
    return len(s) * fontsize_pt * 0.19


def plot_loadings_by_tissue(loadings, samples, colors, factors=None,
                            tissues=None, factor_colors=None,
                            normalise=True, title=None, ylabel='Loadings',
                            slot_w=5.0, row_h=7.0, row_gap=1.0,
                            fs_label=6.5, fs_tick=5.5, point_size=5.0,
                            spread=(0.1, 0.9), row_labels=True,
                            label_tissues=True):
    """
    Median and 10-90 % loading per tissue, ONE ROW PER factor.

    Laid out like the loadings block of the gene figures: a millimetre page
    plan sized from the tissue count, each tissue a coloured band behind its
    column, and a colour swatch with 45-degree names underneath.  Unlike that
    version no factors share a row -- every component or pattern gets its own
    panel, coloured from tab10 and named in the corner.

    loadings -- EL table path, or samples x factors frame
    samples  -- samples table path, or Series mapping sample to tissue
    colors   -- tissue/colour table path, or {tissue: hex}
    normalise-- rescale each sample to sum to 1 first, so a row reads as
                "fraction of this gene's expression" rather than raw weight

    Returns {'fig', 'axes', 'ax_swatch', 'tissues', 'factors'}.
    """
    EL = read_loadings(loadings)
    tissue = read_samples(samples)
    cmap = read_tissue_colors(colors)

    if normalise:
        EL = EL.div(EL.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    factors = list(factors or EL.columns)

    t = tissue.reindex(EL.index).dropna()
    if t.empty:
        raise ValueError('no samples shared between the loadings and the '
                         'samples table -- check that the labels match')
    EL = EL.loc[t.index]
    if tissues is None:
        tissues = sorted(t.unique())

    missing = [x for x in tissues if x not in cmap]
    if missing:
        raise KeyError(f'no colour given for: {", ".join(map(str, missing))}')

    K, N = len(factors), len(tissues)
    if factor_colors is None:
        tab10 = plt.get_cmap('tab10').colors
        factor_colors = [tab10[i % len(tab10)] for i in range(K)]

    # ---- page plan (mm) ---------------------------------------------------
    m_l = m_r = m_t = m_b = 2.0
    y_lab = 9.0                      # gutter for the y tick labels
    swatch_h = 1.4
    head = 6.0 if title else 0.0

    # The 45-degree tissue names set both the band beneath the swatch and the
    # left margin: anchored ha='right' they run down AND to the left, so a
    # fixed band clips them the moment the names are longer than 'Cerebellum'.
    names = [str(x).replace('_', ' ') for x in tissues] if label_tissues else []
    diag = max((_text_w(n, fs_tick) for n in names), default=0.0) * 0.7071
    tick_h = diag + 2.0

    load_w = slot_w * N
    lx = max(m_l + y_lab, m_l + diag - 0.5 * slot_w)
    W = lx + load_w + m_r
    H = m_t + head + K * (row_h + row_gap) + swatch_h + tick_h + m_b
    page = _Page(W, H)
    y0 = m_t + head

    if title:
        page.text(W / 2, m_t, title, ha='center', va='top',
                  fontsize=fs_label * 1.25)

    lo_q, hi_q = spread
    axes = []
    for i, factor in enumerate(factors):
        ax = page.ax(lx, y0 + i * (row_h + row_gap), load_w, row_h)
        axes.append(ax)
        c = factor_colors[i]
        for j, ti in enumerate(tissues):
            ax.axvspan(j - 0.5, j + 0.5, color=cmap[ti], alpha=0.18,
                       lw=0, zorder=0)
        top = 0.0
        for j, ti in enumerate(tissues):
            vals = EL.loc[t.index[t == ti], factor].dropna()
            if not len(vals):
                continue
            q1, q9 = np.quantile(vals, lo_q), np.quantile(vals, hi_q)
            top = max(top, q9)
            ax.plot([j, j], [q1, q9], color=c, lw=0.7, zorder=3)
            ax.scatter([j], [float(np.median(vals))], color=c, s=point_size,
                       lw=0, zorder=4)
        ax.set_xlim(-0.5, N - 0.5)
        ax.set_ylim(-0.05, max(top, 0.05) * 1.1)
        ax.set_xticks([])
        ax.tick_params(axis='y', labelsize=fs_tick, pad=1.0)
        ax.locator_params(axis='y', nbins=2)
        if row_labels:
            ax.text(0.995, 0.95, str(factor), transform=ax.transAxes,
                    ha='right', va='top', fontsize=fs_tick, color=c, zorder=6,
                    bbox=dict(facecolor='white', alpha=0.7, pad=0.6,
                              edgecolor='none'))
    if ylabel:
        axes[0].set_ylabel(ylabel, fontsize=fs_label, labelpad=2)

    # ---- tissue swatch and names -----------------------------------------
    base = y0 + K * (row_h + row_gap)
    ax_s = page.ax(lx, base, load_w, swatch_h)
    ax_s.set_xlim(-0.5, N - 0.5); ax_s.set_ylim(0, 1); ax_s.axis('off')
    for j, ti in enumerate(tissues):
        ax_s.add_patch(Rectangle((j - 0.42, 0), 0.84, 1,
                                 facecolor=cmap[ti], edgecolor='none'))
        if label_tissues:
            page.text(lx + (j + 0.5) * slot_w, base + swatch_h + 0.8,
                      str(ti).replace('_', ' '), rotation=45, ha='right',
                      va='top', rotation_mode='anchor', fontsize=fs_tick)

    return {'fig': page.fig, 'axes': axes, 'ax_swatch': ax_s,
            'tissues': list(tissues), 'factors': factors}

import os, sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress


def read_components(rds, k=10):
    """EF_smooth from torino_K<k>, plus genomic positions and chromosome."""
    os.environ.setdefault('R_HOME', f'{sys.prefix}/lib/R')   # conda ships R here
    import rpy2.robjects as ro
    b = ro.r['readRDS'](str(rds)).rx2(f'torino_K{k}')
    coords = np.asarray(b.rx2('coords'))[1:-1]               # [0] is a placeholder
    ef = np.asarray(b.rx2('EF_smooth'))[1:-1]
    pos = np.array([int(str(c).split(':')[1]) for c in coords])
    return ef, pos, str(coords[0]).split(':')[0]


def _flatten(y, strand='+'):
    """Divide out the 5'->3' coverage ramp, then scale so 1 = the 99th centile."""
    x = np.arange(1., len(y) + 1)
    y = y / np.quantile(y, 0.99)
    m = y > 0.25
    if m.sum() > 2:
        slope, icpt, *_ = linregress(x[m], y[m])
        if (slope > 0) == (strand == '+'):
            y = np.where(y > 0.1, y / np.maximum(x * slope + icpt, 0.1), y)
    return np.minimum(y / np.quantile(y, 0.99), 1.)


def plot_components(rds, k=10, palette='tab10', strand='+', order=None,
                 width=5.5, row_h=0.42, fontsize=7, ax=None):
    """Panel 1B: one normalised coverage track per component, stacked.

    order -- 1-based component numbers in draw order (also renumbers the labels)
    """
    ef, pos, chrom = read_components(rds, k)
    order = list(order or range(1, k + 1))
    colors = (sns.color_palette(palette, len(order))
              if isinstance(palette, str) else list(palette))

    axes = ax if ax is not None else plt.subplots(
        len(order), 1, figsize=(width, row_h * len(order)),
        gridspec_kw=dict(hspace=0))[1]
    fig = axes[0].figure

    for i, (f, a, c) in enumerate(zip(order, axes, colors)):
        y = _flatten(ef[:, f - 1], strand)
        a.fill_between(pos, 0, y, color=c, alpha=.3, lw=0)
        a.plot(pos, y, color=c, alpha=.9, lw=1)
        a.set(xlim=(pos[0], pos[-1]), ylim=(0, 1.15), xticks=[], yticks=[])
        a.spines[:].set_visible(False)
        a.text(1.01, .02, f'Component {i + 1}', transform=a.transAxes,
               fontsize=fontsize, va='bottom')

    t = axes[0]                                              # 0-1 scale, drawn once
    t.plot([-.012, -.012], [0, 1 / 1.15], transform=t.transAxes,
           c='.35', lw=.6, clip_on=False)
    for v, s in ((1 / 1.15, '1'), (0, '0')):
        t.text(-.02, v, s, transform=t.transAxes, ha='right', va='center',
               fontsize=fontsize * .85, c='.35')

    span = pos[-1] - pos[0]                                  # 3-5 round ticks
    step = next(s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000,
                            2000, 5000, 10000, 20000, 50000, 100000)
                if span / s <= 5)
    ticks = np.arange(np.ceil(pos[0] / step) * step, pos[-1], step)
    b = axes[-1]
    b.set_xticks(ticks, [f'{v / 1000:,.0f}' for v in ticks], fontsize=fontsize)
    b.spines['bottom'].set_visible(True)
    b.tick_params(length=2, width=.5, pad=2)
    b.set_xlabel(f'{chrom} position (kb)', fontsize=fontsize)
    fig.supylabel('Coverage components', fontsize=fontsize, x=.02)
    return fig, axes
