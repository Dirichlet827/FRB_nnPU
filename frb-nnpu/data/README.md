# Analysis tables

These are selected, row-aligned measurements and derived features from the authors’ analysis. The public CHIME/FRB Collaboration releases are the scientific data sources. Please cite the catalog papers when using their data.

| Release | Data archive | Paper |
| --- | --- | --- |
| [Catalog 1](https://chime-frb.ca/catalogs/catalog1) | [10.11570/21.0007](https://doi.org/10.11570/21.0007) | [The First CHIME/FRB Fast Radio Burst Catalog](https://doi.org/10.3847/1538-4365/ac33ab) |
| [Repeaters (2023)](https://chime-frb.ca/catalogs/repeaters) | [10.11570/23.0004](https://doi.org/10.11570/23.0004) | [CHIME/FRB Discovery of 25 Repeating Fast Radio Burst Sources](https://doi.org/10.3847/1538-4357/acc6c1) |
| [Catalog 2](https://chime-frb.ca/catalogs/catalog2) | [10.11570/25.0066](https://doi.org/10.11570/25.0066) | [The Second CHIME/FRB Catalog of Fast Radio Bursts](https://arxiv.org/abs/2601.09399) |

## Sample construction

- [train.csv](train.csv) preserves the original order of 486 selected Catalog 1 rows, 19 additional confirmed repeater rows and 14 candidate rows. The 37 labeled positives comprise 18 + 19. The candidate rows carry label 0. Six TNS names occur twice, so 519 rows represent 513 distinct names. Never join these inputs by name alone.
- [catalog2.csv](catalog2.csv) retains the 3,270 selected Catalog 2 sources. The sample uses the first component of the earliest burst per source with the flux and fluence measurements required for this analysis. The code starts from these selected rows. It does not reproduce all catalog cleaning decisions from raw survey files.
- The test set removes all 501 Catalog 2 rows with a TNS name present in the training data. This reproduces the archived 2,769 rows in the same order. The original name rule cannot resolve every alias. Four test rows carry a Catalog 1 flag. Treat independence at the physical source level with care.

## Columns

| Field | Meaning |
| --- | --- |
| origin, tns_name | Processing block and TNS burst name |
| label | 1 for an observed repeater, 0 for unlabeled at the sample epoch |
| dm_excess | DM after NE2001 Galactic disk subtraction, in pc cm⁻³. The 2023 rows use dm_exc_1_ne2001. |
| peak_mhz, low_mhz, high_mhz | Observed peak and band edges in MHz |
| width_s | Observed fitburst temporal width in seconds |
| flux_jy, fluence_jy_ms | Peak flux density in Jy and specific fluence in Jy ms |
| catalog1_flag | Catalog 1 association flag supplied for Catalog 2 rows |
| paper_z | Archived or reconstructed redshift used in the distance audit |
| paper_band_mhz, paper_log_width_ms | Archived rest-frame bandwidth in MHz and log₁₀ rest-frame width in ms |
| paper_log_energy, paper_log_luminosity, paper_log_tb | Archived log₁₀ quantities in erg, erg s⁻¹ and K |

The paper pathway restores linear width with 10 raised to paper_log_width_ms. Both pathways use Q = peak_mhz / band_mhz, retaining the study’s observed peak and rest-frame bandwidth convention. The corrected pathway uses the measurements and labels independently of all paper_* columns.

## Provenance

Training measurements were aligned using the saved Catalog 1 row indices, a one-to-one match of name and peak frequency for the 19 new repeaters, and the saved candidate order. Catalog 2 measurements were aligned by name and row order. Name and peak frequency were checked before merging. For the 19 added repeaters, the archived widths and bandwidths imply the same redshift 0.002248 for all rows. This is recorded solely to reconstruct the historical inputs. Recomputing their redshifts from the measurements gives a range of about 0.074–1.772. All redshifts in this analysis are DM estimates.
