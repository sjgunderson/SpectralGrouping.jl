# Joint Cash on multiple incident grids

Prepare each group of detector spectra on the incident grid appropriate to
its response. For Chandra HETG, put the two MEG orders in one group and the two
HEG orders in another. Each source model is evaluated on its group's incident
grid and folded independently through each order's response. The fit sums
the orders' Cash contributions into one MEG subtotal and one HEG subtotal.
[Single-grid fitting and statistic selection](fitting.md)

```julia
import SpectralFitting as SF
import SpectralGrouping as SG

# The four loaded orders have attached, channel-aligned backgrounds.
spectral_sets = [(megm1, megp1), (hegm1, hegp1)]
joints = map(spectral_sets) do spectra
    SG.combine_datasets(SG.match_dataset_grids(spectra...); mode = :joint)
end

# One source model per incident grid, in the same order as joints.
models = [meg_source, heg_source]
problem = SF.FittingProblem((models[i] => joints[i] for i in eachindex(joints))...)

# Share every corresponding free parameter across model slots.
SG.tie_all_free!(problem)
stat = SG.grid_statistic(joints...)
cfg = SF.FittingConfig(problem; stat)

total_cash(p) = sum(i -> SF.measure_objective!(cfg, p, i), eachindex(joints))
total_cash(SF.get_value.(cfg.u0))
```

The same pattern works for any number of prepared joint datasets and for
groups with different numbers of orders. Each dataset must select Cash
when passed to `grid_statistic` on its own. Each order retains its detector
counts and any measured background. The likelihood adds the fixed scaled
background to the folded source. Coadd orders for display after fitting.

Reusing a Julia model object creates separate SpectralFitting model entries
with independent free parameters. `SG.tie_all_free!(problem)` ties the
corresponding free parameters to model slot 1. It resolves component
labels for composites, including wrapped composites, and checks that every
slot has the same free parameter selectors before making any ties. Call it
before creating `SF.FittingConfig`. For a subset of parameters, use
`SF.bindall!` or `SF.bind!` so parameters such as cross-calibration constants
can vary independently. For repeated names in a composite model, qualify
the component, for example
`SF.bindall!(problem, (:a1, :K))` or
`SF.bind!(problem, (1, :a1, :K) => (2, :a1, :K))`. For cached
XRayPlasmaModels.jl models, construct one model per incident grid with the same
AtomDB object. Each model has its own synthesis cache and shares the atomic
tables.

## Bounded Optimization.jl fit

Install Optimization, OptimizationOptimJL, and ForwardDiff in the notebook
environment. Paste the [bounded fit helper](examples/bounded-cash.jl) into a
cell or include it from the repository checkout.

```julia
include("docs/examples/bounded-cash.jl")
result = fit_bounded_cash(cfg)

meg_cash, heg_cash = result.stats   # HETG example
global_cash = sum(result.stats)
```

The helper reads the initial free parameters and bounds from `cfg.u0`. Each
initial value must lie strictly inside its bounds. The solver uses
`Optim.Fminbox(Optim.LBFGS())` and ForwardDiff to optimize scaled coordinates
`p = x .* scale`. `SF.finalize_result` receives the parameters in physical
units. The result's `u` holds those physical parameters, while the embedded
optimizer solution's `u` holds the scaled coordinates.

`SF.measure_objective!(cfg, p, i)` evaluates one model/data pair. The general
`SF.fit` optimizer path sums all pairs internally, and the bounded helper
sums them explicitly. Use `result.stats[i]` for one pair and
`sum(result.stats)` for the total Cash statistic. In SpectralFitting 0.7.x,
`SF.measure(stat, result)` reports the first result slice.
