# Quantification Methods

mokume supports multiple protein quantification methods, each suited to different experimental designs and goals.

## Overview

| Method | Description | Requires FASTA | `--quant-method` |
|--------|-------------|:--------------:|------------------|
| **piBAQ** | Paralog-aware iBAQ with explicit shared-peptide allocation | Yes | `pibaq` |
| **TopN** | Average of N most intense peptides | No | `top<N>` (`top3`, `top5`, ...) |
| **MaxLFQ** | Pairwise peptide ratios and least-squares protein profiles | No | `maxlfq` |
| **DirectLFQ** | Intensity traces with hierarchical alignment | No | `directlfq` |
| **Sum** | Sum of all peptide intensities | No | `sum` |
| **Ratio** | Log2 sample/reference per plex (PS protocol) | No | `ratio` |
| **Virtual-reference median** | Weighted median of PSM log2 profiles aligned to each other (TMT) | No | `vref-median` |
| **TMT Abundance** | Median of log2 peptide intensities | No | `abd` |
| **TMT Reporter Intensity** | Sum of raw reporter intensities | No | `intensity` |
| **Median** | Median of peptide intensities | No | `median` |
| **Peptide Count** | Distinct canonical peptides per (protein, sample) from feature QPX | No | `peptide-count` |
| **Spectral Count** | Unique spectra per (protein group, sample) from paired PSM/feature QPX | No | `spectral-count` |

All aggregation methods run in the Rust kernel. piBAQ obtains its theoretical
peptide map from the base pyOpenMS dependency; all other methods run purely in
Rust with no extra dependency.

## Choosing a Method

```mermaid
graph TD
    A[What type of experiment?] --> B{Label-free?}
    A --> C{TMT/iTRAQ?}
    B --> D{Need absolute<br/>quantification?}
    D -->|Yes| E[piBAQ<br/>requires FASTA]
    D -->|No| F{Best accuracy?}
    F -->|Yes| G[MaxLFQ or<br/>DirectLFQ]
    F -->|Simple| H[TopN or Sum]
    C --> I{Multi-plex with<br/>reference channels?}
    I -->|Yes| J[Ratio or<br/>vref-median / Sum + IRS]
    I -->|No| K[vref-median, Median,<br/>or Sum]
```

## piBAQ (Paralog-Aware iBAQ)

The original **iBAQ** definition divides summed peptide intensities by the
number of theoretically observable peptides per protein:

$$\text{iBAQ} = \frac{\sum \text{peptide intensities}}{\text{theoretical peptide count}}$$

The commonly cited observable window is stated in the Usage Notes of
[Krey et al. 2018 *Scientific Data*](https://www.nature.com/articles/sdata2018128):
the denominator counts theoretical tryptic peptides between 6 and 30 amino
acids. Mokume now uses 30 as the upper-bound default everywhere. Its shared
feature-filter default remains `--min-aa 7`, so the out-of-the-box Mokume
window is 7–30; pass `--min-aa 6` when reproducing the cited 6–30 definition.

Mokume calls its family-aware extension **piBAQ**. It retains that iBAQ
scaling while assigning shared peptides explicitly. Peptides are assigned to
canonical entries unless an alternative isoform has its own uniquely mappable
peptide. Shared-peptide allocation follows the gpGrouper area rule
([Saltzman et al. 2018 *MCP* 17:2270](https://www.mcponline.org/content/17/11/2270));
the foundational iBAQ definition comes from
[Schwanhäusser et al. 2011 *Nature* 473:337](https://doi.org/10.1038/nature10098).
For each sample independently:

- If at least one mapped member has positive proteotypic-peptide intensity, the shared peptide is allocated in proportion to those member intensities. A zero-signal member receives exactly zero.
- If every mapped member has zero proteotypic-peptide intensity, the shared peptide is split equally among them.

Each shared peptide is counted once, so its allocated intensities sum to the observed intensity. The resulting per-member numerator is divided by that member's owned theoretical-peptide count.

The default standalone option `--min-anchors 1` (or
`features2proteins --pibaq-min-anchors 1`) implements this rule directly. If
the threshold is raised and no family member reaches it, piBAQ marks the family
`family_only` and forces equal shared-peptide allocation rather than trusting
sub-threshold anchors.

### Shared peptides in `features2proteins` (`--pibaq-shared`)

The rule above is the legacy `proportional` mode. It has two side effects in
large multi-sample studies:

- when no member of a family has a unique peptide (`family_only`), every
  member receives the same equal split of the shared signal, so paralogs get
  identical profiles across samples (perfect artificial co-expression);
- when a member's unique peptides are missing in one sample, its siblings take
  the whole shared signal in that sample (or an equal split if all are
  missing), so values depend on detection rather than abundance.

`features2proteins` therefore defaults to `--pibaq-shared unique`:

- a member value is the sum of its family-unique peptides divided by its
  number of theoretical family-unique peptides; shared peptides never create a
  member value;
- a multi-member family with no unique-peptide evidence is reported as one
  family row, named by its members (`P1;P2;P3`), whose value is all owned
  peptide intensity divided by all owned theoretical peptides
  (`--pibaq-family-rows family-only`, the default; `all` adds a family row for
  every multi-member family, `none` disables them);
- single-member families are unchanged.

`--pibaq-shared stable-ratio` adds shared intensity to members that have unique
evidence in that sample, using one member ratio per shared-peptide member set
estimated across samples (median per-sample share over samples where every
member has unique peptides; otherwise each member's median unique level). A
member without unique evidence in a sample still gets no value there, and its
share in that sample is not given to its siblings. A member with no unique
evidence in any sample gets a zero ratio, so the shared signal of that member
set goes to its siblings. The denominator is the member's owned theoretical
peptides (unique plus shared), as in legacy piBAQ.

`--pibaq-shared proportional` reproduces earlier releases exactly.
`peptides2protein` always uses the legacy rule.

`--pibaq-evidence FILE` writes one TSV row per member and family row:
`row_type` (`member`, `family`, `member_not_quantified`), `family_id`,
`family_members`, `evidence` (`family_only`, `medium`, `high`), the denominator
used (`theoretical_peptides`), theoretical and observed unique/shared peptide
counts, and the number of quantified samples. Rows describe the matrix before
IRS, coverage or correlation filters.

Family discovery proceeds in two layers:

1. **UniProt isoform collapse** — accessions of the form `P05067-2`, `P70255-3` are folded onto their canonical entry (`P05067`, `P70255`). This matches the UniProt convention and absorbs the bulk of "non-canonical isoform with no unique peptide" cases.
2. **Shared-peptide connected components** — proteins are grouped into a family when they share at least `min_shared` (default 2) digested peptides. Singleton families are equivalent to the per-protein baseline.

Power users can override either layer via standalone
`--families families.yaml` or `features2proteins --pibaq-families families.yaml`:

```yaml
families:
  - name: ACT
    members: [P60709, P63261, P68133]   # canonical accessions
  - name: HIST_H2A
    members: [P0C0S5, Q96QV6, P04908]
```

piBAQ requires a **FASTA file** to compute theoretical peptide counts via in-silico digestion.

=== "CLI"

    ```bash
    mokume quantify peptides2protein \
        --fasta proteome.fasta \
        --peptides peptides.csv \
        --enzyme Trypsin \
        --normalize \
        --quant-method pibaq \
        --output proteins-pibaq.tsv
    ```

=== "Python"

    ```python
    import mokume

    mokume.peptides2protein(
        fasta="proteome.fasta",
        peptides="peptides.csv",
        enzyme="Trypsin",
        normalize=True,
        quant_method="pibaq",
        output="proteins-pibaq.tsv",
    )
    ```

!!! note
    piBAQ uses every protease registered by the installed pyOpenMS runtime,
    including `CNBr` and context-dependent rules such as
    `proline endopeptidase`. Python supplies the complete theoretical-peptide
    map and Rust performs the piBAQ aggregation.

The piBAQ output adds three metadata columns to the per-protein long-format table so users can audit protein-family support:

| Column | Type | Meaning |
|--------|------|---------|
| `FamilyId` | string | Canonical accession of the family representative (largest digested-peptide set) |
| `FamilySize` | int | Number of canonical members in the family (1 = singleton, isolated protein) |
| `EvidenceLevel` | enum | `high` (every member reaches the high-anchor threshold) / `medium` (at least one member reaches the minimum) / `family_only` (no member reaches the minimum) |

`family_only` means the data do not provide member-resolving anchor evidence. Shared signal is still conserved and allocated equally among the members it maps to; the final piBAQ values can differ because each member retains its own theoretical-peptide denominator.

Additional piBAQ-derived values:

| Value | Formula | Use Case |
|-------|---------|----------|
| PiBAQNorm | PiBAQ / sum(PiBAQ) per sample | Relative comparison |
| PiBAQLog | 10 + log10(PiBAQNorm) | Visualization |
| TPA | NormIntensity / MW | Total Protein Approach |
| CopyNumber | From ProteomicRuler | Absolute copy numbers |

TPA always uses each protein member's own molecular weight.

## TopN

Averages the **N most intense peptides** per protein per sample. The N is part
of the method name, so `--quant-method top3` averages the 3 most intense
peptides, `top5` the 5 most intense, and so on for any N ≥ 1.

Top3 is the classic choice — it is the named method from
[Silva et al. 2006 *MCP* 5:144](https://doi.org/10.1074/mcp.M500230-MCP200),
which showed that the mean intensity of a protein's three most intense
tryptic peptides scales with protein amount.

```bash
# Top3 (Silva et al. 2006)
mokume quantify features2proteins -p features.parquet -o proteins.csv \
    --quant-method top3

# Any other N — just write it in the method name
mokume quantify features2proteins -p features.parquet -o proteins.csv \
    --quant-method top5
```

!!! tip
    Top3 is a good default for label-free experiments when you don't need absolute quantification.

## MaxLFQ

Mokume implements the **MaxLFQ protein-quantification core** from
[Cox et al. (2014), Eq. 3 and Fig. 2](https://doi.org/10.1074/mcp.M113.031591).
The Rust kernel uses pairwise peptide-species ratios and an unweighted
least-squares solve.
MaxLFQ does not call DirectLFQ, regardless of installed optional packages.

For each protein, the solver:

1. Preserves sequence, modification and charge as the peptide-species identity.
   Feature inputs retain contextual ion maxima before summing repeated
   observations of the same species. Prepared peptide inputs sum duplicate
   species/sample rows. A canonical-only input cannot recover lost species data.
2. Uses positive, finite intensities to calculate median **log2** ratios for
   each sample pair. `--maxlfq-min-ratio-count` sets the required number of
   shared species per pair (default: 2), separately from protein peptide filters.
   Even-sized medians use the midpoint in log space.
   Optional `--stabilize` applies the paper's large-ratio stabilization (Eq. 5)
   to these pairwise ratios before solving the protein profile.
3. Solves the sample-ratio graph without a reference peptide, ridge penalty or
   median-aggregation fallback, then scales the solved profile to the total
   input peptide intensity of the solved samples. Intensity observed only in
   samples left without a valid ratio does not enter the scale.

Samples without a valid ratio remain unquantified (zero in the Rust solver;
absent from positive long-format output and missing in the protein matrix).
Disconnected nontrivial sample components are solved separately and reported
with a warning. Each component keeps the observed total of its own samples; this
is an explicit convention because shared-peptide ratios cannot identify offsets
between disconnected components.
The Rust `solve_max_lfq` result exposes component membership.

Cox et al. (2014) preserve a protein's summed intensity over samples but do not
say whether unquantified samples count toward that sum. MaxQuant output follows
the solved samples. In `proteinGroups.txt` tables from MaxQuant 1.5.5.1
(PXD016836), 1.6.2.10 (PXD024939) and 1.6.5.0 (PXD035780), per-sample
LFQ-to-raw factors were fitted on protein groups whose detected samples all
carry an LFQ value. For groups with an unquantified sample, the LFQ total
predicted from the quantified samples has a median absolute log2 error of 0.04,
0.008 and 0.03, against 0.88, 0.94 and 0.25 when all samples count, and is the
closer prediction for 90%, 93% and over 99% of those groups.

Normalization remains an **explicit upstream step**. Fraction-aware delayed
normalization (the paper's Eq. 1–2) is not implemented. This core is not a complete reproduction of the MaxQuant
workflow. For already normalized input, choose `none` explicitly to avoid
applying another normalization step.

`--stabilize` is **off by default** and is accepted only with MaxLFQ, by both
`quantify features2proteins` and `quantify peptides2protein`. For each protein
and sample pair, let `x = max(n_A, n_B) / n_shared`. Eq. 5 sets
`w = clip((x - 2.5) / 2.5, 0, 1)` and combines the median log2 peptide ratio
with the log2 ratio of total peptide intensities using weights `1-w` and `w`.
Thus at least 40% overlap retains the ordinary ratio; at most 20% overlap uses
the total-intensity ratio; intermediate overlap blends them in log space.
The original minimum shared-species requirement still applies. Zero overlap
never creates a ratio, and stabilization cannot connect disconnected components.

This adapts the weight to observed peptide overlap, not to known condition
labels or true fold changes. Random missingness can also produce low overlap,
so stabilization can worsen some ratios and does not guarantee greater accuracy.
The run log records the setting, minimum ratio count, and numbers of protein
groups and sample pairs assigned positive stabilization weights. Those counts
describe where the rule was applied, not where accuracy improved.

```bash
mokume quantify features2proteins -p features.parquet -o proteins.csv \
    --quant-method maxlfq --maxlfq-min-ratio-count 2 \
    --run-normalization none --sample-normalization none

mokume quantify peptides2protein --quant-method maxlfq -p peptides.csv -o proteins.tsv \
    --maxlfq-min-ratio-count 2 --threads 24

# Optional large-ratio stabilization for prepared peptide input
mokume quantify peptides2protein --quant-method maxlfq -p peptides.csv -o proteins.tsv \
    --stabilize --threads 24
```

Rust's `max_lfq` and `max_lfq_with_samples` return `Result` so numerical
failures are propagated rather than replaced with another algorithm. The
configurable Rust solver is `solve_max_lfq_with_stabilization`. Older serialized
Rust configurations without the new field retain disabled stabilization and
minimum ratio count 2.

The independent third-party [iq implementation](https://github.com/tvpham/iq)
is useful for checking within-component log ratios. Its published R solver
uses a mean-log intensity anchor and quantifies isolated samples by a median;
these conventions differ from the profile-total scaling and unsupported-sample
handling used here. It is not an original-author MaxLFQ library.

Verification of the unstabilized core on 2026-09-09 used the published `iq::maxLFQ` R function
(source file `R/iq.R`, R 4.5.3), not an installed original-author library.
The extracted function file, including its provenance comments, had SHA256
`ad7a6aff88aa5a4dd45457e5e679a306bfd359d006c3c516cb8a8fca169df329`.
With seed 42, 38 synthetic matrices covered 2–100 samples and missing values;
the common comparison used minimum ratio count 1. The largest within-component
log2-ratio difference was 1.75e-13 (rounded upward). After explicitly adjusting
iq's scale to the Cox total-intensity convention, the largest relative error
was 6.88e-14. One isolated-sample output differed as described above. These are
synthetic correctness checks, not performance benchmark results.

A separate real-input check used the local PXD000279 OpenMS/quantms QPX
reprocessing (feature SHA256
`4be9ba9da7241acfd05d81945694353b8ebfec6c91e103353c6bb3d673373621`).
Its 1,302,231 feature rows cover six samples and 143 fraction runs. The native
pipeline, with both normalization options set to `none` and minimum ratio count
2, returned 5,400 protein groups and 29,349 finite protein/sample values.
From sorted input/output protein identifiers, seed 42 selected 100 proteins
with at least two shared species for every sample pair, so iq's minimum-one
pair rule and the native minimum-two rule used the same graph. Inputs retained
1,850 species and 2,262 missing species/sample cells. All 600 output values
passed predeclared `rtol=1e-10, atol=1e-6` after total-intensity rescaling;
the maximum relative error was 5.94e-14 and the maximum pairwise log2-ratio
difference was 1.04e-13 (both rounded upward).

This check used explicit DuckDB preparation matching native ingestion,
including its existing policy of retaining null `unique` annotations. The
former Python feature loader required `unique = 1` and returned no rows for
this QPX, whose `unique` column is entirely null. Retaining unknown uniqueness
does not establish that these are biologically unique peptides. The check establishes solver
agreement on matching input, not full Rust/Python pipeline agreement.

The local protein table contains unnormalized Top3 results, not original
MaxQuant LFQ output. The SDRF, RAW manifest and checksum list all omit fraction
6 of `Hela_Ecoli30_red` (143 rather than the design's 144 runs). Therefore this
is neither an exact reproduction of the original data processing nor a
validation of delayed normalization. The preserved run/fraction metadata and
unnormalized feature input do provide a concrete future test case for Eq. 1–2.

## DirectLFQ

**DirectLFQ** (Ammar et al., 2023) uses hierarchical normalization with variance-guided pairwise alignment. When used as the quantification method, it handles both normalization and quantification. It runs natively in the Rust kernel with no extra dependency.

!!! note
    When `--quant-method directlfq` is selected, the kernel handles normalization
    and quantification through the DirectLFQ estimator. External run/sample
    normalization defaults to `none`; non-`none` values are rejected.
    `--directlfq-no-sample-normalization` skips DirectLFQ's global sample
    normalization (directlfq's `deactivate_normalization`), so sample loading
    differences stay in the protein intensities. Use it when many proteins
    change in the same direction, where the global alignment would shift the
    unchanged background.

```bash
mokume quantify features2proteins \
    -p features.parquet -o proteins.csv \
    --quant-method directlfq
```

## Sum (All Peptides)

Simply sums all peptide intensities per protein per sample. The simplest approach, useful as a baseline.

## Ratio (PS Protocol)

For **multi-plex TMT experiments with reference channels**, the ratio method computes log2(sample/reference) for each peptidoform and charge in each plex, then aggregates to protein level via median.

```text
PSM intensities → average fractions → divide by reference → log2
→ median by peptide in each plex → median over plexes
→ median by protein → wide matrix
```

This method requires an SDRF file to detect reference samples and plexes.
A ratio compares the same peptidoform at the same charge in both channels: an
oxidized peptide is never divided by its unmodified form, so a peptide whose
sample and reference channels have only different forms has no ratio. A
peptide is a sequence; its ratio in a plex is the median over its peptidoforms
and charge states, and each peptide counts once in the protein median.
`--min-unique` applies per (protein, sample) and counts the peptides with a
ratio there, that is, with a positive intensity in the sample and in its plex
reference; the peptidoforms and charge states of a peptide count once. The DEqMS peptide counts
of the Rust kernel count the same peptides.

For replicated conditions, `--min-sample-correlation <r>` can remove samples
whose normalized log2 protein profile has mean Pearson correlation below `r`
to its same-condition peers. The filter runs before protein coverage,
imputation, and batch correction, so neither imputed values nor batch-adjusted
values can inflate the QC score.

```bash
mokume quantify features2proteins \
    -p features.parquet -o proteins.csv -s experiment.sdrf.tsv \
    --quant-method ratio \
    --coverage-threshold 0.65
```

!!! info
    Ratio quantification handles cross-plex normalization inherently via
    per-plex reference division. Combining it with `--irs` is rejected.

## Virtual-reference median (TMT)

For **multiplexed (TMT/iTRAQ) data without a usable reference channel**, the
`vref-median` method works on log2 ratios instead of summed intensities. A
feature row is one PSM with all of its reporter channels.

```text
for each PSM row r and observed channel c:   d[r, c] = log2 x[r, c] - mean_c' log2 x[r, c']
shift s[r] = median_c ( d[r, c] - q[c] ),  q[c] = wmedian_r ( d[r, c] - s[r] ),  c observed by at least two PSMs
shape u[c] = smedian_r ( d[r, c] - s[r] )
size b = imedian_r ( slope of d[r, .] on u ),  one for all plexes of the protein
profile p[c] = m + b * ( u[c] - m ),  m = mean of u over the channels of the plex
protein value in channel c = 2 ^ ( p[c] + imedian_r ( s[r] + mean_c' log2 x[r, c'] ) )
wmedian: weighted median, the value of one PSM
smedian, imedian: from three effective PSMs on, n = (sum w)^2 / sum w^2, the mean of the values
         over the middle 1/n of the cumulative weight; up to two the weighted mean (smedian)
         or wmedian (imedian); linear in between
         (without scan measures, below, all PSMs weigh the same: b is 1 and the medians are the ordinary one)
```

1. Each PSM is centred on the mean log2 intensity of the channels it observes
   (a virtual reference), so its absolute intensity cancels and one bright PSM
   cannot outweigh the others, as it does in `sum`.
2. The profile of the protein is taken from the centred values in two parts, its
   shape and its size. Peptides isolated together with the identified one shrink
   the profile of a PSM and mostly keep its shape, while noise changes the shape.
   So all PSMs give the shape and the clean ones the size:
    - The shape is taken channel by channel, over all PSMs that observe the sample,
      by how many PSMs the weights effectively hold, `n = (sum of weights)^2 / sum
      of squared weights` (Kish, Survey Sampling, Wiley 1965). Up to two it is
      their weighted mean. From three on it is the weighted Hyndman–Fan type 7
      median (Akinshin, Weighted quantile estimators, 2023, arXiv:2304.07265), the
      mean of the PSM values over the middle `1/n` of the cumulative weight. Between
      two and three the two are blended linearly.
    - The size is a median over the slopes of the PSMs on the shape, with the same
      rule but for few PSMs: up to two effective ones it is the slope of the heavier
      one, because a mean would let the one with more co-isolated signal lower a
      large change. A PSM that misses channels counts by the part of the shape that
      it observes.
    - The plexes of a protein share one size. Sizes of their own differ mostly by
      noise, which would stretch the plexes against each other. A run that misses a
      channel belongs to the plex that has it.
    - What a channel adds to all proteins, as when more peptide was labelled in it,
      stays in the shape and in the PSMs. It brings the size of a protein that hardly
      changes close to 1, so that its PSMs are averaged, and a large change keeps its
      size.

   A PSM's pull vanishes with its weight, so one with almost none does not decide
   between two heavier ones. PSMs of equal weight, as in a file without the measures
   below, keep the size of their shape, so the value is their median.
3. The mean of a PSM depends on which channels it observes, and one nearly empty
   channel can move it far. So each PSM is shifted by its median distance to the
   protein's values, and the values are taken again from the shifted PSMs, up to
   ten times or until the shifts settle: a median polish (Tukey, Exploratory Data
   Analysis, Addison-Wesley 1977). These passes use the weighted median without
   interpolation, because with it the shifts do not settle; the shape and the size
   are taken once from the aligned PSMs. Only channels that at least two PSMs of the
   protein observe enter the distance; a PSM that shares no channel with another
   one keeps its mean.
4. The protein's median PSM level (mean log2 intensity plus shift) is added back,
   so the output stays on an intensity scale and downstream steps (IRS, imputation,
   differential expression) read it like any other intensity matrix. Within a
   sample, values of different proteins are comparable only roughly.

PSM weights: peptides isolated together with the identified one add the mean
channel profile of their plex to its reporter ions, which pulls its ratios
towards 1. Three measures of a PSM tell how much: its purity, the share of the
MS1 signal in the isolation window that belongs to the precursor (the QPX
feature column `parent_ion_fraction`; `precursor_purity` in a file of andes);
its interference, the share that co-isolated peptides add, modelled on the
reporter signal of MS2 scans and, in files that have it for MS3 scans, measured
on the fragments isolated for them (the QPX score `reporter_interference`;
`interference` in a file of andes); and `explained_ion_current`, which andes
writes, how much of the MS2 signal the identified peptide explains: the intensity
of the peaks that fit its fragment ions over that of the spectrum, in which a
peak that fits two ions counts twice. No PSM is left out for them. mokume learns
how much each measure tells in the data at hand and weighs every PSM by it:

```text
E = a * interference + c * (1 - purity) + u * unexplained,  at most 0.95
weight = (1 - E)^2
```

`unexplained` is 1 minus the percentile rank of the PSM's `explained_ion_current`
among the PSMs of its run: how much of a scan a peptide explains depends on the
instrument and its settings, so only the order counts.

The PSMs of one protein in one plex should show one profile. `a`, `c` and `u` (not
negative) are the least squares fit, over all proteins, of how far each PSM
deviates from the weighted mean of the protein's other PSMs towards the mean
profile of the plex, repeated until the coefficients settle; the experimental
design is not used. Only PSMs that observe every channel of their plex enter
the fit: a PSM that misses a channel shares its signal among the others, which
would read as a deviation. A nearly empty channel therefore leaves few PSMs to
learn from; without any complete PSM all PSMs weigh the same. The log reports the
coefficients, and warns when they have not settled after 30 rounds. A measure
that does not follow the deviations gets a coefficient near 0, one that has the
same value everywhere gets 0. A PSM without interference or purity takes the
median of the PSMs that have it, and one without `explained_ion_current` takes
the middle rank; a value that is not a number counts as missing. Files without
any measure give the unweighted median. The other methods do not use these
weights.

The coefficients are shared by all plexes of the input. What a measure tells
depends on the acquisition, so quantify plexes measured with different methods,
such as MS2 and SPS-MS3 reporters, in separate calls.

The weights do not remove the added signal, and all channels of a plex receive
it in the same scans, so replicate channels agree on the error it leaves. limma
and DEqMS therefore [add this error to their
test](differential-expression.md#co-isolated-peptides-in-tmt-data).

Plexes: PSMs are aligned through the samples they have in common, so the values
of a protein in two plexes without a common sample are not brought to one scale.
Use a reference channel and `--irs` for that.

Missing channels: a PSM with missing channels is aligned to the protein on the
channels it observes, and it does not contribute to the missing ones; a protein channel
observed by no PSM stays missing. When several channels of one PSM belong to
the same sample, all of them enter the PSM mean and the sample takes the mean
of their centred values. PSMs that observe fewer than two samples carry no
ratio and are skipped; input with no such PSM at all (long-format tables with
one channel per row such as MSstats) is rejected, and so is label-free input
whose rows list intensities from several runs. `--min-unique` applies per
(protein, sample) and, like the DEqMS peptide counts, counts only the peptides
of the PSMs that were centred; with `--min-unique 1`, a single-PSM protein
reproduces that PSM's reporter intensities before the samples are normalized
(exactly, with `--sample-normalization none`).

Normalization: by default the samples are centred by the ratios of the
proteins (`--protein-median-center`, below). `--sample-normalization
global-median` or `condition-median`, and `--normalization-proteins`, scale the
reporter intensities instead, before the PSMs are centred;
`--sample-normalization none` leaves the samples as measured. Sample
normalizations that rewrite peptide cells (`hierarchical`, `quantile`,
`median-center`, ...) are rejected.

```bash
mokume quantify features2proteins \
    -p features.parquet -s experiment.sdrf.tsv -o proteins.csv \
    --quant-method vref-median --min-unique 2
```

Validation: on two PRIDE mixtures with known ratios that no step had seen
(PXD030340 and PXD033711, reporters in MS3), the PSM weights, ratio centring and
the co-isolation error in the DE test together lowered the share of unchanged
proteins in the DEqMS list at an adjusted p-value of 0.05 from 71.8 % to 7.6 %,
and the ratio error to 0.37 of its value without them. The list is still above
the nominal 5 %, and MS2 reporters were not tested. Setup, intervals and limits:
[TMT known-ratio benchmark](https://github.com/bigbio/mokume/tree/main/benchmarks/tmt-known-ratios).

## Protein-level median centring

`--protein-median-center` runs after aggregation and after `--irs`: each
sample is scaled by one factor (a shift in log2 for the log2-valued `ratio` and
`abd`), so within-sample protein ratios stay. It is the default for
`vref-median`.

The factor comes from the ratios of the proteins, not from their levels. With
the log2 value $y_{ps}$ of protein $p$ in sample $s$,

$$a_p = \operatorname{mean}_s\left(y_{ps} - b_s\right), \qquad
b_s = \operatorname{median}_p\left(y_{ps} - a_p\right)$$

are repeated until the offsets $b_s$ settle, over the samples that have the
protein and the proteins that at least two samples have. This is the idea of the
median of ratios of [Anders and Huber 2010 *Genome Biology*
11:R106](https://doi.org/10.1186/gb-2010-11-10-r106), for tables with missing
values.

- A changing protein moves the median of the ratios by one rank, whatever its
  level. The median level moves with every changing protein that crosses it, and
  with every weak protein that a sample misses.
- One rank is worth more where the samples scatter more, so the gain over the
  median level is largest between similar samples and small between very different
  ones.
- The offsets have a median of 0, so an empty channel does not move the other
  samples. If they do not settle, because some samples share few proteins, a
  warning says so.
- It assumes that most proteins do not change in one direction. If a third of
  them go up together, the others come out slightly low; if more than half do, no
  centring on all proteins is right. Then name proteins that stay constant with
  `--normalization-proteins`: it scales the reporter intensities by those
  proteins before the PSMs are centred, and replaces this centring.

Centring runs before the sample-correlation and coverage filters,
imputation and batch correction. It works with every intensity method;
`peptide-count` and `spectral-count` reject it.

## TMT Abundance

The `abd` method computes protein abundance as the **median of log2-transformed peptide intensities** per (protein, sample). Non-positive intensities are treated as missing.

```bash
mokume quantify features2proteins -p features.parquet -o proteins.csv \
    --quant-method abd
```

## TMT Reporter Intensity

The `intensity` method computes protein abundance as the **sum of raw reporter intensities** per (protein, sample) in linear space — no log transform, no aggregation choice.

```bash
mokume quantify features2proteins -p features.parquet -o proteins.csv \
    --quant-method intensity
```

## Peptide and Spectral Counts

`peptide-count` is the feature-level identification-depth metric: it counts
distinct modification-stripped sequences per protein/sample. It requires
run/sample normalization `none` and does not accept IRS because intensity
scaling cannot change peptide membership.

```bash
mokume quantify features2proteins -p features.parquet -o proteins.csv \
    --quant-method peptide-count
```

`spectral-count` instead requires matching PSM-level and feature-level QPX
parquets plus SDRF. A PSM's `feature_id` resolves its protein group from the
feature table's `pg_accessions` (falling back to `anchor_protein`). Mokume
removes decoys and maps runs to samples through the SDRF. If a PSM has an
`additional_scores` entry named `rank`, only rank 1 is kept. Each distinct
`(run_file_name, scan, sequence)` then counts once, using the complete scan
integer array. Repeated PSMs of the same peptide in one spectrum are collapsed;
different peptides in a chimeric spectrum each count once. A spectrum/sequence
key with conflicting protein-group or sample assignments is rejected.
Protein ambiguity within one linked feature remains one sorted protein-group
key. PSM rows without a matching feature link are not counted. As with
`peptide-count`, intensity normalization and IRS are rejected.

```bash
mokume quantify features2proteins --psm identifications.psm.parquet \
    --parquet quantified.feature.parquet \
    --sdrf experiment.sdrf.tsv -o spectral_counts.csv \
    --quant-method spectral-count
```

## Standard Output Format

All quantification methods produce a standard `Intensity` column in long format, which the pipeline converts to wide format (proteins x samples) for the final output.
