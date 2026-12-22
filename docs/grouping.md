# Group a detector spectrum

Detector bins are the measured channels of a PHA spectrum. Grouping adds
adjacent detector channels and sums the corresponding rows of the response.
The incident energy grid where the source model is evaluated and the ARF
retain their original resolution.

## Select the channels

Start from the original PHA. If needed, pass the response and background
paths to `OGIPDataset` with `response`, `ancillary`, and `background`.
For RGS spectra with descending detector energies, call
`restore_detector_bounds!(data)` after loading and before masking or
converting to count density. That copies both RMF EBOUNDS by channel label.
SpectralFitting can issue its alignment warning during loading, before the
restore call. Reload and reapply any cuts that used the old bounds.

```julia
using SpectralFitting, SpectralGrouping

data = OGIPDataset("source.pha")
# restore_detector_bounds!(data)  # for descending RGS detector energies
mask_energies!(data, 0.5, 8.0)
```

The grouping uses the current selection of good-quality channels. Groups stop
at masked rows, bad-quality rows, missing channel labels, and gaps in the RMF
EBOUNDS. Build a new plan whenever you change the channel selection.

## Choose a grouping rule

| To group by | Call | Criterion |
| --- | --- | --- |
| Observed counts | `group_counts(data, 20)` | At least 20 source-region counts when the target can be reached |
| Channel width | `group_width(data, 4)` | Four adjacent detector channels per complete bin |
| Signal-to-noise | `group_snr(data, 5.0; max_channels=30)` | S/N of at least 5 when the target can be reached within 30 channels |
| OGIP grouping flags | `group_ogip(data)` | Use the PHA's `GROUPING` flags within each contiguous selected segment |

The count and S/N rules use raw source-region counts, including background
events in that region. Apply them before background subtraction.
`group_snr` uses the square root of the summed observed counts as the
signal-to-noise ratio. Use `max_channels` with counts or S/N to limit the
width. Bins that fall short of a target remain active.

Each call returns a new dataset. It sums the source and matching background
channels, along with the corresponding detector rows of the RMF.
SpectralGrouping ignores the PHA's `STAT_ERR` values and recomputes each
one-sigma statistical error from the summed observed counts. It uses the
ISIS Poisson rebinning rule, taking the square root of the bin total and
assigning a one-count error to an empty bin. For rates and densities the
package sums in count space, then converts the counts and errors back
to the spectrum's units. Keep the source and background measurements
separate, and attach any per-channel PHA scale factors before grouping.
[RGS channel scalings](rgs-channel-scalings.md)

## Reuse a grouping plan

Use a plan to check which bins met the target, sum a native-grid prediction,
or supply one grouping per observation to a joint fit.

```julia
plan = grouping_plan(data, :counts, 20)
grouped = grouped_dataset(data, plan)
short_bins = findall(.!plan.met_target)
lo, hi = grouped.energy_low, grouped.energy_high

# Supply your folded counts in the original PHA channel order.
# grouped_prediction = group_sum(plan, folded_native_counts)
```

`group_sum` takes one bin-integrated value per original source channel,
including channels outside the selected range. Use the paired
`energy_low` and `energy_high` arrays to preserve gaps in a plot.

## Fit grouped data

Pass the grouped spectrum to a SpectralFitting problem. For a chi-squared
fit with SpectralFitting 0.7.x, store the grouped spectrum in the statistic's
preferred units so the stored one-sigma errors are converted before they
are squared.

```julia
stat = ChiSquared()
set_units!(grouped, SpectralFitting.preferred_units(grouped, stat))
problem = FittingProblem(PowerLaw() => grouped)
```

For W-stat with a measured background, keep raw on/off counts and prepare
a joint dataset, including for a single observation.
[Joint fitting and statistics](fitting.md#choose-the-fit-statistic)
