# torino_utils

Analysis tooling for [Torino](https://github.com/cfbuenabadn/torino), with a
self-contained worked example on macaque *SYNGR1*.

## What the method does

Torino discovers isoform structure from RNA-seq **without a reference
transcriptome**. It factorizes per-base read coverage across a locus
(samples × positions) into `K` latent components by empirical Bayes Poisson
matrix factorization:

- **components** — smooth coverage shapes along the locus, each a candidate
  pattern of exon usage
- **loadings** — how much each sample uses each component

Splice junctions then resolve components into discrete **coverage patterns**
with exon boundaries, which can be compared against an annotation. **SSMD**
(strictly standardized mean difference) scores each isoform for tissue-specific
usage, with a null fitted across genes and converted to FDR.

Because tissue labels enter only at the final scoring step, the components
themselves are an unsupervised readout of isoform diversity.

## The example: macaque *SYNGR1*

Synaptogyrin-1 carries a brain-enriched isoform, so it shows the full chain on
one locus. Fitting `K = 10` components across 157 well-covered samples (of 177) from
seven tissues resolves 4 coverage patterns, and their usage is strongly
tissue-partitioned even though no tissue label reaches the model:

| median usage | Brain | Cerebellum | Heart | Kidney | Liver | Ovary | Testis |
|---|---|---|---|---|---|---|---|
| pattern 1 | — | — | **0.55** | 0.22 | 0.33 | 0.19 | 0.17 |
| pattern 2 | — | 0.04 | — | 0.14 | 0.18 | 0.30 | 0.30 |
| pattern 3 | **0.99** | 0.68 | 0.27 | 0.57 | 0.39 | 0.53 | 0.50 |
| pattern 4 | — | **0.23** | — | 0.02 | — | 0.02 | — |

Brain is almost entirely one pattern, and the pattern dominating heart is
absent from both neural tissues. Pattern 4 is specific to cerebellum and
absent from brain — the kind of within-brain difference that motivates keeping
cerebellum out of brain's comparison background, and vice versa, in the
grouping table. SSMD scores the locus strongest in heart (2.42) and brain
(1.97).

Two notebooks, run from `examples/`:

| notebook | what it shows |
|---|---|
| `SYNGR1_macaque_example.ipynb` | components → coverage patterns → per-tissue usage → annotation |
| `SSMD_macaque_example.ipynb` | tissue-specific usage, p-values and FDR |

## Layout

**Input** — provided, not derived:

| file | |
|---|---|
| `examples/data/Macaque_SYNGR1.csv.gz` | per-base coverage over the locus, one row per sample |
| `examples/data/Macaque.junctions.tab.gz` | split-read counts per junction (`.tbi` index alongside) |
| `examples/data/Macaque.EL_corrected.chr10.tsv.gz` | isoform usage across chr10, SYNGR1's chromosome — the SSMD input |
| `examples/data/Macaque.SYNGR1.exons_annotation.bed.gz` | Ensembl exons for SYNGR1, for annotating patterns |
| `examples/data/Macaque.samples.tsv` | sample → tissue |
| `examples/data/Macaque.tissue_colors.tsv` | tissue → colour, for plotting |
| `examples/data/Macaque.tissue_groups.tsv` | tissue → tested group, and which groups to keep out of each other's background |

**Result** — produced by the example:

| file | |
|---|---|
| `examples/results/Macaque_SYNGR1.rds` | the factorization: components, loadings, ELBO, coordinates |

**Code**:

| file | |
|---|---|
| `scripts/torino_isoforms.py` | components → junction-resolved patterns; annotation against a reference |
| `scripts/torino_plots.py` | coverage, isoform-structure and loading figures |
| `scripts/torino_ssmd.py` | SSMD, p-values, FDR |
| `examples/example_scripts/run_torino_SYNGR1_macaque.R` | fits the factorization |
| `examples/example_scripts/Torino.SYNGR1_macaque.sh` | Slurm wrapper for the above |

## Running it

The factorization needs more memory than a login node allows, so submit it:

```bash
cd examples/example_scripts
sbatch Torino.SYNGR1_macaque.sh
```

It rewrites `examples/results/Macaque_SYNGR1.rds` byte-for-byte (verified), so
the notebooks can equally be run against the committed fit.

The fit is cheap: about **3.5 minutes of CPU** and **under 1 GB** of memory.
It is effectively single-threaded, so extra cores do not help. Wall time is
dominated by I/O latency and node contention rather than computation — the
same fit has taken 19 and 79 minutes on different nodes for identical CPU
time — so request wall time generously and do not read it as a cost estimate.

Requires the `torino` R package (≥ 0.2.0) and, for the pattern notebook,
`bedtools` on `PATH` — pybedtools shells out to `intersectBed`.

## Scope

Macaque only, by design: no human data belongs in this repository, and
`.gitignore` guards against it.
