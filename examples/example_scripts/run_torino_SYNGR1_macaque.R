#!/usr/bin/env Rscript
#
# Torino factorization of macaque SYNGR1
# ======================================
# Decomposes per-base RNA-seq coverage across the SYNGR1 locus into K latent
# coverage components, one loading per sample, using torino::run_torino_gene().
#
# SYNGR1 (synaptogyrin-1) is a good demonstration locus: it carries a
# brain-enriched isoform, so the components separate neural from non-neural
# tissue without any tissue label being given to the model.
#
# Inputs  : ../data/Macaque_SYNGR1.csv.gz   per-sample coverage over the locus
# Output  : ../results/Macaque_SYNGR1.rds   $gene, $torino_K10, $coords_all
#
# Parameters
# ----------
#   K          = 10    number of components
#   seed       = 1     reproducibility
#   min_counts = 100   drop poorly covered samples (keeps 157 of 177)
#   n          = auto  bin adjacent bases to bound memory; 36,016 bases over
#                      this locus selects n = 3, giving 12,005 columns
#   strip_sample_suffix
#                      'Macaque_Brain_7dpb_6053.Brain' -> 'Macaque_Brain_7dpb_6053',
#                      so sample ids match ../data/Macaque.samples.tsv
#
# Usage (arguments optional; defaults are the example):
#   Rscript run_torino_SYNGR1_macaque.R [gene] [K] [counts_csv] [out_rds]
#
# This needs more memory than a login node allows. Submit it:
#   sbatch Torino.SYNGR1_macaque.sh

suppressWarnings({
  .libPaths(c('/project/yangili1/cfbuenabadn/R/x86_64-pc-linux-gnu-library/4.1',
              '/software/R-4.1.0-el8-x86_64/lib64/R/library'))
})

suppressPackageStartupMessages(library(torino))

# resolve paths relative to this script, so the example runs wherever it sits
script_dir <- function() {
  cmd <- commandArgs(trailingOnly = FALSE)
  f <- grep('^--file=', cmd, value = TRUE)
  if (length(f) == 1) return(dirname(normalizePath(sub('^--file=', '', f))))
  getwd()
}
EXAMPLES <- dirname(script_dir())

argv <- commandArgs(trailingOnly = TRUE)
arg  <- function(i, default) if (length(argv) >= i && nzchar(argv[i])) argv[i] else default

gene_name   <- arg(1, 'SYNGR1')
K           <- as.integer(arg(2, '10'))
counts_path <- arg(3, file.path(EXAMPLES, 'data', 'Macaque_SYNGR1.csv.gz'))
out_path    <- arg(4, file.path(EXAMPLES, 'results', 'Macaque_SYNGR1.rds'))

cat('torino', as.character(packageVersion('torino')), '|', R.version.string, '\n')
cat('gene  :', gene_name, '| K =', K, '\n')
cat('counts:', counts_path, '\n')
cat('out   :', out_path, '\n\n')

result <- run_torino_gene(
    gene_name           = gene_name,
    K                   = K,
    counts_path         = counts_path,
    out_path            = out_path,
    min_counts          = 100,
    n                   = 'auto',
    seed                = 1,
    strip_sample_suffix = TRUE
)

cat('\nSaved elements:', paste(names(result), collapse = ', '), '\n')
cat('Done.\n')
