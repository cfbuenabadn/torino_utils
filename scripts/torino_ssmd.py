"""
torino_ssmd — per-isoform SSMD, per-gene p-values and FDR, for any species.

Three inputs, none of them species-specific:

    el        isoform x sample matrix, '#Chr start end pid gid strand' then
              one column per sample
    metadata  a sample -> tissue table
    groups    OPTIONAL tissue -> group table, to merge several sample tissues
              into one tested tissue (several brain regions into 'Brain', the
              two heart chambers into 'Heart', ...)

Nothing about which tissues exist, what they are called, or how they group is
written into this module: it all comes from the metadata and the optional
grouping table, so the same code runs on human, cattle or any other panel.

    from torino_ssmd import run_ssmd
    res = run_ssmd('EL.tsv.gz', 'samples.tsv', groups='tissue_groups.tsv')
    res['ssmd'], res['median_diff'], res['pval'], res['fdr']

Method, unchanged from the pipeline this replaces
-------------------------------------------------
Per isoform and tested tissue:
    SSMD = (mean_tissue - mean_other) / sqrt(var_tissue + var_other)
    median_diff = median_tissue - median_other
Per tissue an empirical null N(mu, sigma) is fitted to the trimmed centre of
the isoform SSMDs, giving Z = (SSMD - mu) / sigma.  Per gene the extreme value
over its m isoforms gives p = 1 - Phi(max Z)^m, and FDR is BH with a Storey
pi0.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = ['read_el', 'read_metadata', 'read_tissue_groups', 'build_groups',
           'compute_ssmd', 'compute_pvalues', 'run_ssmd']

META_COLS = ('#chr', 'chr', 'chrom', 'start', 'end', 'pid', 'gid', 'gene',
             'gene_id', 'strand', 'score', 'name')
SAMPLE_ALIASES = ('sample', 'sample_id', 'entity:sample_id', 'samples')
TISSUE_ALIASES = ('tissue', 'tissue_id', 'group', 'label')


# ===========================================================================
# Inputs
# ===========================================================================

def read_el(path, nrows=None):
    """EL matrix -> (values frame indexed by pid, Series pid -> gid)."""
    if isinstance(path, pd.DataFrame):
        df = path.copy()
    else:
        df = pd.read_csv(path, sep='\t', nrows=nrows)
    cols = {str(c).lower(): c for c in df.columns}
    pid = cols.get('pid') or df.columns[3]
    gid = cols.get('gid')
    if gid is None:                       # derive it the way the pipeline does
        df['gid'] = df[pid].astype(str).str.split('.').str[0]
        gid = 'gid'
    samples = [c for c in df.columns if str(c).lower() not in META_COLS]
    values = df.set_index(pid)[samples].apply(pd.to_numeric, errors='coerce')
    genes = pd.Series(df[gid].values, index=df[pid].values, name='gid')
    return values, genes


def read_metadata(path):
    """A sample/tissue table -> Series mapping sample to tissue."""
    if isinstance(path, pd.Series):
        return path
    df = pd.read_csv(path, sep='\t')
    low = {str(c).lower(): c for c in df.columns}
    s_col = next((low[a] for a in SAMPLE_ALIASES if a in low), df.columns[0])
    t_col = next((low[a] for a in TISSUE_ALIASES if a in low and low[a] != s_col),
                 df.columns[1])
    return pd.Series(df[t_col].values, index=df[s_col].values, name='tissue')


def read_tissue_groups(path):
    """
    A tissue grouping table -> (tissue -> group, group -> groups excluded from
    its background).

    Columns: tissue, group, and optionally background_excludes — a
    comma-separated list of OTHER groups that must also be left out of the
    comparison set.  That column is what keeps brain out of cerebellum's
    background and vice versa without naming either here.
    """
    if path is None:
        return {}, {}
    if isinstance(path, dict):
        return dict(path), {}
    df = pd.read_csv(path, sep='\t')
    low = {str(c).lower(): c for c in df.columns}
    t_col = low.get('tissue', df.columns[0])
    g_col = low.get('group', df.columns[1])
    x_col = low.get('background_excludes')

    group_of = dict(zip(df[t_col], df[g_col]))
    excludes: dict = {}
    if x_col is not None:
        for g, raw in zip(df[g_col], df[x_col]):
            if pd.isna(raw) or not str(raw).strip():
                continue
            excludes.setdefault(g, set()).update(
                x.strip() for x in str(raw).split(',') if x.strip())
    return group_of, excludes


def build_groups(metadata, group_of=None, drop_ungrouped=False):
    """
    Sample -> tested tissue.

    A tissue absent from the grouping table becomes its own group, so adding a
    tissue to the metadata never silently drops it; pass drop_ungrouped=True to
    test only what the table names.
    """
    group_of = group_of or {}
    mapped = metadata.map(lambda t: group_of.get(t, None if drop_ungrouped else t))
    return mapped.dropna()


# ===========================================================================
# SSMD
# ===========================================================================

def _isoform_stats(block):
    """Mean and variance per isoform over one set of columns, NaN-aware."""
    not_nan = (~np.isnan(block)).astype(np.float32)
    zeroed = np.where(np.isnan(block), 0.0, block)
    count = not_nan.sum(axis=1)
    mean = zeroed.sum(axis=1) / np.where(count > 0, count, np.nan)
    sq = np.where(np.isnan(block), 0.0, (block - mean[:, None]) ** 2)
    var = sq.sum(axis=1) / np.where(count > 1, count - 1, np.nan)
    return mean, var


def compute_ssmd(el, metadata, groups=None, tissues=None,
                 drop_ungrouped=False, nrows=None, verbose=True):
    """
    Per-isoform SSMD and median difference, one column per tested tissue.

    Returns {'ssmd', 'median_diff'} — isoforms x tissues, with the gene id as
    the first column.
    """
    values, genes = read_el(el, nrows=nrows)
    meta = read_metadata(metadata)
    group_of, excludes = read_tissue_groups(groups)

    shared = values.columns.intersection(meta.index)
    if len(shared) == 0:
        raise ValueError(
            'no sample names shared between the EL matrix and the metadata — '
            f'EL has e.g. {list(values.columns[:2])}, '
            f'metadata has e.g. {list(meta.index[:2])}')
    if verbose and len(shared) < len(values.columns):
        print(f'  {len(values.columns) - len(shared)} EL columns have no '
              f'metadata and are ignored', flush=True)

    values = values[shared]
    sample_group = build_groups(meta.loc[shared], group_of, drop_ungrouped)
    values = values[sample_group.index]

    tissues = list(tissues or sorted(sample_group.unique()))
    mat = values.values.astype(np.float32)
    pos = {s: i for i, s in enumerate(values.columns)}

    ssmd = np.full((mat.shape[0], len(tissues)), np.nan, dtype=np.float32)
    mdiff = np.full((mat.shape[0], len(tissues)), np.nan, dtype=np.float32)

    for k, t in enumerate(tissues):
        drop = {t} | set(excludes.get(t, ()))
        ti = [pos[s] for s in sample_group.index[sample_group == t]]
        oi = [pos[s] for s in sample_group.index[~sample_group.isin(drop)]]
        if verbose:
            print(f'  {t:28s} {len(ti):5d} vs {len(oi):5d} samples', flush=True)
        if not ti or not oi:
            continue
        t_mean, t_var = _isoform_stats(mat[:, ti])
        o_mean, o_var = _isoform_stats(mat[:, oi])
        with np.errstate(invalid='ignore', divide='ignore'):
            ssmd[:, k] = (t_mean - o_mean) / np.sqrt(t_var + o_var)
        # An isoform with no measured sample in a tissue gives an all-NaN
        # slice; nanmedian warns and returns NaN, which is the right answer.
        with np.errstate(invalid='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                mdiff[:, k] = (np.nanmedian(mat[:, ti], axis=1)
                               - np.nanmedian(mat[:, oi], axis=1))

    idx = pd.Index(values.index, name='pid')
    out = {}
    for name, arr in (('ssmd', ssmd), ('median_diff', mdiff)):
        df = pd.DataFrame(arr, index=idx, columns=tissues)
        df.insert(0, 'gid', genes.reindex(idx).values)
        out[name] = df
    return out


# ===========================================================================
# Null fit, p-values, FDR
# ===========================================================================

def fit_null(vals, trim_lo=0.05, trim_hi=0.90):
    """N(mu, sigma) fitted to the trimmed centre of one tissue's SSMDs.

    The left tail is tissue-depleted isoforms and the right tail is real
    signal; both are trimmed so the null describes the background only.
    """
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return np.nan, np.nan
    lo, hi = np.quantile(vals, trim_lo), np.quantile(vals, trim_hi)
    core = vals[(vals >= lo) & (vals <= hi)]
    if len(core) < 10:
        return np.nan, np.nan
    mu, sigma = norm.fit(core)
    return float(mu), float(sigma)


def storey_pi0(pvals, lambda_=0.5):
    p = np.asarray(pvals, dtype=float)
    p = p[~np.isnan(p)]
    if len(p) == 0:
        return 1.0
    return float(min((p > lambda_).sum() / (len(p) * (1 - lambda_)), 1.0))


def bh_fdr(pvals, pi0=1.0):
    """Benjamini-Hochberg with a Storey pi0, enforcing monotonicity."""
    pvals = np.asarray(pvals, dtype=float)
    out = np.full(len(pvals), np.nan)
    idx = np.where(~np.isnan(pvals))[0]
    p = pvals[idx]
    m = len(p)
    if m == 0:
        return out
    order = np.argsort(p)
    ranks = np.argsort(order) + 1
    raw = np.minimum(pi0 * p * m / ranks, 1.0)
    stepped = raw[order]
    for i in range(m - 2, -1, -1):
        stepped[i] = min(stepped[i], stepped[i + 1])
    out[idx] = stepped[np.argsort(order)]
    return out


def gene_pval(max_z, m):
    """p = 1 - Phi(max_z)^m, in log space so very small p does not underflow."""
    if np.isnan(max_z) or m < 1:
        return np.nan
    log_cdf = norm.logcdf(max_z)
    # exp(m*log_cdf) reaches 1.0 for a strongly significant gene, so log1p(-1)
    # legitimately returns -inf; that is the underflow case handled below, not
    # an error worth warning about.
    with np.errstate(divide='ignore', invalid='ignore'):
        log_surv = np.log1p(-np.exp(m * log_cdf))
    if np.isnan(log_surv) or np.isinf(log_surv):
        return np.finfo(float).tiny
    return float(np.exp(log_surv))


def compute_pvalues(ssmd, median_diff=None, gid_col='gid',
                    trim_lo=0.05, trim_hi=0.90,
                    fdr_levels=(0.01, 0.05, 0.10), verbose=True):
    """
    Gene-level p-values and FDR from the per-isoform SSMD table.

    Returns null_fit, zscore_isoform, obs_max_ssmd, obs_max_z,
    obs_median_diff, argmax_isoform, n_isoforms, pval, fdr and one boolean
    table per FDR level.
    """
    tissues = [c for c in ssmd.columns if c != gid_col]
    gene_ids = ssmd[gid_col].values
    genes = np.unique(gene_ids)
    gpos = {g: i for i, g in enumerate(genes)}

    null, z = [], np.full((len(ssmd), len(tissues)), np.nan, dtype=np.float32)
    for k, t in enumerate(tissues):
        mu, sigma = fit_null(ssmd[t].values, trim_lo, trim_hi)
        if np.isnan(mu):
            if verbose:
                print(f'  {t:28s} skipped — too few isoforms', flush=True)
            continue
        z[:, k] = (ssmd[t].values.astype(float) - mu) / sigma
        null.append({'tissue': t, 'mu': mu, 'sigma': sigma})
        if verbose:
            print(f'  {t:28s} mu={mu:+.4f} sigma={sigma:.4f}', flush=True)
    null_df = pd.DataFrame(null).set_index('tissue')

    zi = pd.DataFrame(z, index=ssmd.index, columns=tissues)
    zi.insert(0, gid_col, gene_ids)

    shape = (len(genes), len(tissues))
    obs_s = np.full(shape, np.nan, dtype=np.float32)
    obs_z = np.full(shape, np.nan, dtype=np.float32)
    obs_m = np.full(shape, np.nan, dtype=np.float32)
    niso = np.zeros(shape, dtype=np.int32)
    pval = np.full(shape, np.nan, dtype=np.float64)
    argmax = np.full(shape, None, dtype=object)

    for gene, grp in ssmd.groupby(gid_col):
        gi = gpos[gene]
        for k, t in enumerate(tissues):
            if t not in null_df.index:
                continue
            raw = grp[t].dropna()
            if raw.empty:
                continue
            mu, sigma = null_df.loc[t, 'mu'], null_df.loc[t, 'sigma']
            zv = (raw.values - mu) / sigma
            a = int(np.argmax(zv))
            niso[gi, k] = len(raw)
            obs_s[gi, k] = raw.values[a]
            obs_z[gi, k] = zv[a]
            pval[gi, k] = gene_pval(zv[a], len(raw))
            argmax[gi, k] = raw.index[a]
            if median_diff is not None and raw.index[a] in median_diff.index \
                    and t in median_diff.columns:
                obs_m[gi, k] = median_diff.loc[raw.index[a], t]

    fdr = np.full_like(pval, np.nan)
    for k, t in enumerate(tissues):
        if t not in null_df.index:
            continue
        pi0 = storey_pi0(pval[:, k])
        null_df.loc[t, 'pi0'] = pi0
        fdr[:, k] = bh_fdr(pval[:, k], pi0)
        if verbose:
            n_valid = int((~np.isnan(pval[:, k])).sum())
            n_sig = int((fdr[:, k] <= 0.05).sum())
            print(f'  {t:28s} pi0={pi0:.3f}  FDR<=0.05: {n_sig}/{n_valid}',
                  flush=True)

    def _df(arr):
        d = pd.DataFrame(arr, index=genes, columns=tissues)
        d.index.name = gid_col
        return d

    out = {'null_fit': null_df, 'zscore_isoform': zi,
           'obs_max_ssmd': _df(obs_s), 'obs_max_z': _df(obs_z),
           'obs_median_diff': _df(obs_m), 'argmax_isoform': _df(argmax),
           'n_isoforms': _df(niso), 'pval': _df(pval), 'fdr': _df(fdr)}
    for lvl in fdr_levels:
        out[f'sig_{lvl:g}'] = _df(fdr) <= lvl
    return out


# ===========================================================================
# Driver
# ===========================================================================

def run_ssmd(el, metadata, groups=None, out_dir=None, tissues=None,
             drop_ungrouped=False, nrows=None, trim_lo=0.05, trim_hi=0.90,
             verbose=True):
    """
    SSMD, median difference, p-values and FDR in one call.

    `out_dir` writes the same file names the pipeline produces: ssmd.tsv.gz
    and median_diff.tsv.gz at the top, the rest under PVal/.
    """
    if verbose:
        print('SSMD per isoform', flush=True)
    s = compute_ssmd(el, metadata, groups=groups, tissues=tissues,
                     drop_ungrouped=drop_ungrouped, nrows=nrows,
                     verbose=verbose)
    if verbose:
        print('\nNull fit and gene p-values', flush=True)
    p = compute_pvalues(s['ssmd'], s['median_diff'], trim_lo=trim_lo,
                        trim_hi=trim_hi, verbose=verbose)

    res = {**s, **p}
    if out_dir:
        pval_dir = os.path.join(out_dir, 'PVal')
        os.makedirs(pval_dir, exist_ok=True)
        s['ssmd'].to_csv(os.path.join(out_dir, 'ssmd.tsv.gz'), sep='\t')
        s['median_diff'].to_csv(os.path.join(out_dir, 'median_diff.tsv.gz'),
                                sep='\t')
        p['null_fit'].to_csv(os.path.join(pval_dir, 'null_fit.tsv'), sep='\t')
        for k, v in p.items():
            if k == 'null_fit':
                continue
            v.to_csv(os.path.join(pval_dir, f'{k}.tsv.gz'), sep='\t')
        if verbose:
            print(f'\nwrote {out_dir}', flush=True)
    return res
