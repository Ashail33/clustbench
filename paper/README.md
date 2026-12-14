# Papers

| paper | source | PDF |
|---|---|---|
| **Review of Big Data Clustering Methods** (MEng research assignment, Stellenbosch, 2024) | — | [`clustering-review-maharaj-2024.pdf`](clustering-review-maharaj-2024.pdf) |
| **Clustbench: A Reproducible, Trajectory-Instrumented, Self-Extending Benchmark for Clustering Algorithms** | [`clustbench/clustbench.tex`](clustbench/clustbench.tex) | [`clustbench/clustbench.pdf`](clustbench/clustbench.pdf) |
| **Synthesising Clustering Algorithms from Benchmark Failure Modes** (FMM/LMM/AMM, TBMM/FLHMM, MRIC, RAPID, AURA, META-CLUSTERER, `louvain_knn`, learned routers, `rl_pipeline`, `lmm_fast`, the MCG micro-cluster graph family) | [`algorithms/algorithms.tex`](algorithms/algorithms.tex) | [`algorithms/algorithms.pdf`](algorithms/algorithms.pdf) |

The two 2026 papers are companions: the first describes the harness and what
it measures, the second the algorithms built with it. They share
[`references.bib`](references.bib) and the figures in [`figures/`](figures/).

## December 2026 revision

Both papers use the [October 16 archive](https://github.com/Ashail33/clustbench/tree/1932d58/docs).
The live dashboard uses a later training protocol. Its results cannot be
substituted for the October measurements. The 2024 review is unchanged.

- The original main analysis ranked individual seeds. The correction
  matches 139 complete tasks and averages seeds in each of 28 configurations
  before ranking. The missing result is robust mean shift on inverse PCA
  with 400 observations, 50 features, five clusters and seed four.
- The [main summary](../docs/data/summary.json) and the two rank figures use
  configuration blocks. Holm adjustment covers all 1,830 algorithm pairs.
  The original claim that router v3 significantly outperformed LMM is withdrawn.
- The algorithms paper reports descriptive ranks by overall mean. Equal
  means rounded to 12 places share the first occupied position. Its LOFO
  column covers the seven routers in the [family exclusion archive](../docs/data/router_lofo.json).
  Historical stacker scores may contain information from related tasks.
- Six of the seven OOD generators also appear in the main grid. MCG settings
  were chosen using OOD results. The dual basis was developed on curved shapes.
  These comparisons describe development performance.
- The shapes sweep had 11,340 attempts, including 12 failures scored as zero.
  The graph timing comparison uses [the combined graph archive](../docs/data_fastgraph/results_all.json).

## Rebuilding and checking

From the repository root, with Python 3.12 and a TeX installation containing
pdflatex and BibTeX, run the following commands.

```bash
python -m pip install -c requirements-research.txt -e '.[test,fast]'
make -C paper check
make -C paper -B all
```

The check recomputes the main statistics and verifies all 37 rows in the
final standings table against the archived scores, times and family exclusions.
It also checks selected secondary results and sweep counts. It requires no
dataset downloads. It does not rerun training or verify the historical
development rounds.

The PDFs build from the committed figures. The optional command
`make -C paper figures` redraws the plots and reruns the gallery and manifold
examples with the installed implementation. Those two illustrations can
change with code, solver or training data versions. For the October
illustrations use the committed PDFs.

Tables marked "round N" in the algorithms paper are taken from the round in
which that version was introduced, as recorded in
[`docs/ALGORITHM_ANALYSIS.md`](../docs/ALGORITHM_ANALYSIS.md).
