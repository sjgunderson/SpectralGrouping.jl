# SpectralGrouping.jl

Group X-ray spectra by detector channel, fit observations with different
responses in SpectralFitting.jl, and plot individual or combined spectra.
SpectralGrouping works with OGIP PHA spectra and their RMF and ARF responses.

## Install

Use Julia 1.10 or later and SpectralFitting 0.7.3 or 0.7.4. In Julia's
package prompt (press `]`), add General and AstroRegistry if they are
absent. [SpectralFitting 0.7 documentation](https://juliaastro.org/SpectralFitting.jl/v0.7/)

```text
registry add General
registry add https://github.com/astro-group-bristol/AstroRegistry
```

In your analysis environment, install the package from GitHub. Add
CairoMakie 0.15 if you want to render plots.

```julia
using Pkg

Pkg.add(url="https://github.com/sjgunderson/SpectralGrouping.jl")
Pkg.add(name="SpectralFitting", version="0.7.4")
Pkg.add(Pkg.PackageSpec(name="CairoMakie", version="0.15"))  # optional plotting
```

For a local checkout, use `Pkg.develop(path="/path/to/SpectralGrouping.jl")`.

## Group and plot one observation

Load the original PHA. Give `OGIPDataset` the `response`, `ancillary`, and
`background` paths explicitly if it cannot resolve them from the PHA.
For RGS spectra with descending channel energies, restore both RMF channel
bounds before applying the energy cut. [RGS guide](docs/rgs-channel-scalings.md)

```julia
using SpectralFitting, SpectralGrouping

data = OGIPDataset("source.pha")
mask_energies!(data, 0.5, 8.0)  # keV
grouped = group_counts(data, 20)
```

The target is 20 observed source-region counts per bin. The grouping
preserves detector gaps and keeps bins that fall short of the target.
The result is a new dataset, so you can try other groupings on `data`.

```julia
using CairoMakie

p = plot_data(grouped; xaxis=:energy, normalization=:rate)
display(p.figure)
```

## Choose a workflow

| Goal | Guide |
| --- | --- |
| Group by counts, width, signal-to-noise, or PHA flags | [Group a dataset](docs/grouping.md) |
| Fit multiple observations with a common source and their own responses | [Match grids and fit spectra](docs/fitting.md) |
| Fit native on/off counts on several incident grids | [Multi-grid W-stat](docs/multi-grid-wstat.md) |
| Coadd for display, plot residuals, unfold a spectrum, or customize its style | [Plotting](docs/plotting.md) |
| Fit or plot RGS spectra with channel-dependent AREASCAL and BACKSCAL | [RGS channel scalings](docs/rgs-channel-scalings.md) |

The plotting guide includes a synthetic example that runs without observation
files. [Synthetic plotting example](docs/plotting.md#run-the-synthetic-example)

## Run the checks

From a local checkout, run the package tests in the project environment.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```
