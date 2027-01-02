# TMT known ratios

How well `features2proteins --quant-method vref-median` and the differential
expression after it recover known changes in TMT mixtures of two or three
species: one species kept constant, one spiked at known levels across the
channels. Every protein of the spiked species changes by a known ratio and
every protein of the constant one does not.

Measures, for comparisons between spike levels:

- **Wrong share of the list:** unchanged proteins, or changed ones with the
  wrong sign, among those DEqMS reports at a Benjamini–Hochberg adjusted
  p-value of at most 0.05. It should be about 5 %.
- **Found:** changed proteins with the right sign, ranked ahead of the same
  number of unchanged ones (1 to 5 % false positives).
- **Ratio error:** median absolute log2 error of the changed proteins against
  their known ratio, on the proteins every compared build quantifies.

Intervals are 95 % bootstrap intervals, with the proteins of a sample resampled
together across its runs.

## Unseen data (PRIDE, scored once)

The rule was written down before any file was downloaded. The baseline is
mokume before the three TMT steps below, which are part of 0.2.0; none of them
had seen these samples.

- **PXD030340:** yeast at 0, 1, 2 and 8 parts in constant HeLa (TMT11), Orbitrap
  Fusion Lumos, reporters in SPS-MS3. Four acquisitions of one sample are
  averaged first.
- **PXD033711:** *E. coli* at 1, 2 and 4 parts in constant HeLa (TMTpro, the
  nine channels that hold HeLa), Orbitrap Fusion Lumos, reporters in MS3.

Both were searched with andes at 1 % PSM and protein FDR, with shuffled
entrapment proteins, and quantified with each mokume build from the same
search output, with command-line defaults otherwise.

<p align="center">
  <img src="figures/unseen_steps.png" alt="Three panels: the wrong share of the DEqMS list falls from 71.8 % to 7.6 %, changed proteins found rise from 1,314 to 8,686, and the ratio error falls to 0.37 of its value without the steps, as each step is added" width="100%">
</p>

| Both samples, each counted once | Without the three steps | With them (0.2.0) | Change (95 % interval) |
|---|---|---|---|
| Wrong share of the list | 71.8 % | 7.6 % | −64.2 points (−65.5 to −62.8) |
| Found at equal false positives | 1,314 | 8,686 | +7,371 (+7,111 to +7,619) |
| Ratio error | 1 | ×0.372 | ×0.359 to ×0.391 |

| Sample | Wrong share | Found | Ratio error |
|---|---|---|---|
| PXD030340 (mean of four runs) | 72.5 → 8.3 % | 482 → 616 | ×0.62 (0.58 to 0.69) |
| PXD033711 | 71.1 → 6.9 % | 832 → 8,070 | ×0.22 (0.22 to 0.23) |

The steps, in the order of the figure:

1. **Co-isolation error in the test:** limma and DEqMS add the reporter error
   that co-isolated peptides cause in all replicates of a group to the standard
   error of each log2 fold change. Replicate variance cannot show it.
2. **Ratio centring:** samples are centred by the ratios of the proteins, not
   their levels (`--protein-median-center`, the default for `vref-median`).
3. **Shape and size:** a protein's profile takes its shape from all PSMs and
   its size from the clean ones.

Limits:

- Both samples read their reporters in MS3, so this test says nothing about MS2
  reporters, where co-isolation matters most. It also uses a second species
  large enough to pull the old normalization off, so the size of the gain does
  not carry over to ordinary cohorts.
- The list is still not calibrated: 7.6 % wrong at a nominal 5 %. In
  PXD033711 the unchanged proteins stay 0.05 to 0.11 log2 off.
- Step 3 adds little here: found +7 (+1 to +14), ratio error ×0.966 (0.941 to
  0.996), wrong share +0.1 points (−0.1 to +0.3).

## Development sets

The steps were developed on 16 known-ratio sets of nine public datasets.
Because they were used during development, these numbers are optimistic; the
[changelog](../../CHANGELOG.md) gives them per step. For example, on eight
two-proteome sets with replicates (PXD007683, PXD020815 with MS2 and with MS3
reporters, PXD021661, PXD027248, PXD040449, PXD043660 and PXD062540), the wrong share of the DEqMS list at an
adjusted p-value of 0.05 falls from 15 % to 6 % on average, and on every set,
once the co-isolation error enters the test.

## Reproduce the figure

`steps.tsv` holds the measured values of the unseen test; `plot.py` draws
`figures/unseen_steps.png` from it:

```bash
python plot.py
```
