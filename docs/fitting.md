# Match grids and fit spectra

An RMF has an incident energy grid for evaluating the source model and
detector channels for comparing the folded prediction with the PHA. Matching
incident grids lets you evaluate one source on a common grid, even when the
observations have different responses. Each response still folds the model
through its own detector channels.

| Goal | Operation | Fit or display bins |
| --- | --- | --- |
| Fit observations together with their own responses | `combine_datasets(matched; mode=:joint)` | One set of fit bins per observation |
| Fit a sum of background-free raw spectra | `combine_datasets(matched; mode=:sum)` | One output detector grid |
| Show several observations as one curve | `plot_data(matched; combine=:exposure)` | One display grid, with the original fit bins available separately |

## Build a joint fit

Load the spectra with their responses and set the detector masks. The
default incident grid includes all native RMF input boundaries in keV.
To supply your own incident grid, use `grid=edges` in
`match_dataset_grids`. The edges must be contiguous and include every
native incident bin boundary.

```julia
using SpectralFitting, SpectralGrouping

data1 = OGIPDataset("first.pha")
data2 = OGIPDataset("second.pha")
for data in (data1, data2)
    mask_energies!(data, 0.5, 8.0)
end

matched = match_dataset_grids(data1, data2; reference=1)
joint = combine_datasets(matched; mode=:joint)
source = PowerLaw()
problem = FittingProblem(source => joint)
stat = grid_statistic(joint)
```

For a single observation, pass `match_dataset_grids([data])` to
`combine_datasets`. To group the fit bins, pass a plan or `nothing` for each
observation through `groupings`. For example, use
`groupings=(grouping_plan(data1, :counts, 20), nothing)` to group only the first.

On each trial, the source is evaluated once. Integrated model bins sum
onto each native incident grid and fold through that observation's ARF,
RMF, exposure, and AREASCAL. The prepared dataset captures the counts,
calibration, and channel selection at construction. If you change any of
these inputs, rebuild the dataset, any plans, and the fit problem.

## Choose the fit statistic

| Prepared input | Statistic selected by `grid_statistic` |
| --- | --- |
| Joint data with measured background | ISIS Cash with a fixed, scaled background |
| Background-free integer Poisson counts on joint bins, or an exact Poisson sum | ISIS Cash |
| Background-free data with systematic errors, weighted joint counts, or a fractional sum | Chi-squared |

For Cash, keep the source-region counts and the measured background
spectrum in the fit. SpectralGrouping scales the measured background
using exposure, BACKSCAL, and AREASCAL and adds it to the folded source
prediction. The Cash statistic evaluates the source-region counts against
that total. It keeps fractional count values, including those recovered
from a PHA rate, and uses ISIS's zero-count and zero-mean conventions.
A negative total predicted count has infinite cost.
For background-free data, the integer count check allows numerical
roundoff, including from converting count rates or densities.
For RGS with per-channel scales, attach them from the original PHA files
before preparing the fit. [RGS channel scalings](rgs-channel-scalings.md)

Start from the original source and background spectra if the background
has already been subtracted. Joint fitting derives statistical variances
from the observed counts and ignores stored PHA statistical errors.

Pass the selected `stat` into `fit`. For example, with OptimizationOptimJL
installed in the analysis environment, the following runs a general
optimizer. Use SpectralFitting's `LevenbergMarquadt()` for least squares.
For a bounded Cash optimizer or to share source parameters across
multiple incident grids, use the multi-grid workflow.
[Multi-grid Cash](multi-grid-cash.md)

```julia
using OptimizationOptimJL: NelderMead

result = fit(problem, NelderMead(); stat)
```

## Fit a sum on one detector grid

Use sum mode for background-free observations with raw nonnegative integer
counts. The reference observation's selected or grouped bins define the
output detector grid, in wavelength by default. Counts and folded
predictions map from each observation's selected native channels by
bin-overlap fractions. Set `coordinate=:energy` to calculate overlaps in keV.
Pass `grid=BinGrid(low, high)` to set paired output bin bounds in that
coordinate. The output grid can crop the covered band.

```julia
combined = combine_datasets(matched; mode=:sum)
summed_problem = FittingProblem(source => combined)
summed_stat = grid_statistic(combined)
```

Fractional overlaps correlate the output bins. `combined.covariance`
contains the full sparse covariance, and a chi-squared fit whitens the data
and predictions using it. If the covariance is singular, use a coarser
detector grid or fit the observations jointly.

## Inspect the folded counts

Evaluate `invokemodel` on the prepared dataset's `model_edges`, then pass
the integrated incident flux to `predict_counts`.

```julia
incident_flux = invokemodel(joint.model_edges, source)
packed_counts = predict_counts(joint, incident_flux)
first_prediction = packed_counts[joint.member_ranges[1]]
first_detector_grid = joint.members[1].grid  # keV
```

For a summed dataset, compare `predict_counts(combined, incident_flux)` with
`combined.counts` on `combined.grid`. Use the summed dataset's own
`model_edges` when evaluating its input flux. For plots of a fit result,
`plot_fit` reads the fitted values and can display each observation's
residuals. [Plot residuals](plotting.md#residuals)
