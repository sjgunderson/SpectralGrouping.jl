"""One spectrum on a physical grid, with display values, errors, and validity."""
struct PlotCurve
    grid::BinGrid
    y::Vector{Float64}
    error::Union{Nothing,Vector{Float64}}
    covariance::Union{Nothing,SparseMatrixCSC{Float64,Int}}
    valid::BitVector
    label::String
    fractional::Bool
    weights::Union{Nothing,Vector{Float64}}
end

"""Numerical curves and axis labels, independent of the plotting backend."""
struct SpectrumPlot
    data::Vector{PlotCurve}
    model::Vector{PlotCurve}
    residuals::Vector{PlotCurve}
    xlabel::String
    ylabel::String
    residual_label::String
    residual_baseline::Float64
    model_data_indices::Vector{Int}
end

SpectrumPlot(data, model, residuals, xlabel, ylabel, residual_label, residual_baseline) =
    SpectrumPlot(data, model, residuals, xlabel, ylabel, residual_label, residual_baseline,
                 collect(eachindex(model)))

const KEV_TO_ERG = 1.602176634e-9

_widths(grid::BinGrid) = grid.high .- grid.low
_plot_label(members) = join((member.label for member in members), " + ")
function _display_coverage(members, background)
    covered = falses(length(first(members).grid))
    for member in members
        if background != :only || !isnothing(member.background)
            covered .|= member.coverage .> 0
        end
    end
    return covered
end

function _display_weights(members, background)
    weights = zeros(length(first(members).grid))
    for member in members
        if background != :only || !isnothing(member.background)
            weights .+= member.weights
        end
    end
    return weights
end

function _power_weights(grid, power, power_scale)
    power == 1 && return ones(length(grid))
    lo, hi = grid.low, grid.high
    weights = if power_scale == :arithmetic
        (lo ./ 2 .+ hi ./ 2) .^ (power - 1)
    elseif power_scale == :geometric
        (sqrt.(lo) .* sqrt.(hi)) .^ (power - 1)
    elseif power == 0
        ratio = lo ./ hi
        (1 .+ ratio .+ ratio .^ 2) ./ (3 .* lo)
    elseif power == 2
        delta = (hi .- lo) ./ lo
        hi .* log1p.(delta) ./ delta
    else
        lo .* hi
    end
    all(x -> isfinite(x) && x >= 0, weights) ||
        throw(ArgumentError("the selected power weighting requires finite, suitable bin boundaries"))
    return weights
end

_zero_energy_edge(grid, coordinate) = coordinate == :energy && iszero(first(grid.low))

function _align_plot_inputs(inputs, matching_coordinate)
    target = inputs.target
    if inputs.summed
        return DetectorAlignment(target.grid, target.coordinate, inputs.members, ones(Int, length(target.grid)))
    end
    coordinate = matching_coordinate
    if isnothing(coordinate)
        zero_edge = _zero_energy_edge(target.grid, target.coordinate) ||
            any(m -> _zero_energy_edge(m.grid, m.coordinate), inputs.members)
        coordinate = zero_edge ? :energy : :wavelength
    end
    grid, _ = _convert_plot_grid(target.grid, target.coordinate, coordinate)
    members = map(inputs.members) do member
        oriented = _orient_plot_member(member, coordinate)
        if oriented.grid.low == grid.low && oriented.grid.high == grid.high
            return oriented
        end
        projection = overlap_projection(oriented.grid, grid)
        return _move_plot_member(oriented, grid, coordinate, projection)
    end
    return DetectorAlignment(grid, coordinate, members, ones(Int, length(grid)))
end

function _align_fit_residuals(members, aligned::DetectorAlignment)
    target = (grid = aligned.grid, coordinate = aligned.coordinate)
    return _align_plot_inputs((; members, target, summed = false), aligned.coordinate).members
end

function _check_matching_coordinate(coordinate)
    isnothing(coordinate) || coordinate in (:energy, :wavelength) ||
        throw(ArgumentError("matching_coordinate must be :energy or :wavelength"))
end

"""
    align_detector_grids(input; model=nothing, unfold=false, matching_coordinate=nothing,
                         reference=nothing, index=1)

Project each observation independently onto the ungrouped common detector grid.
Accepts a `GridMatch`, raw observations, a prepared dataset, or a fit result.
Returns a `DetectorAlignment` with separate counts, covariance, background,
folded model (if supplied by `model` or a result), and geometric coverage.
Set `unfold=true` to also project response sensitivity. Default overlaps are
in wavelength, with an energy fallback for a zero-energy edge.
"""
function align_detector_grids(
    input; model = nothing, unfold::Bool = false, matching_coordinate = nothing,
    reference = nothing, index::Integer = 1,
)
    _check_matching_coordinate(matching_coordinate)
    data, source, extension, fit_stat = _resolve_plot_input(input, model, index, true)
    inputs = _read_plot_inputs(data, source, extension, fit_stat; groupings = nothing,
                               pooling = true, reference, unfold, read_background = true)
    return _align_plot_inputs(inputs, matching_coordinate)
end

function _detector_rebin_map(grid, factor; usable = nothing)
    starts, stops, destinations = Int[], Int[], Int[]
    start = firstindex(grid.low)
    for i in eachindex(grid.low)
        push!(destinations, length(starts) + 1)
        at_end = i == length(grid)
        split = at_end || !_roundtrip_edge(grid.high[i], grid.low[i + 1]) ||
            (!isnothing(usable) && (!usable[i] || !usable[i + 1]))
        if split || i - start + 1 == factor
            push!(starts, start)
            push!(stops, i)
            start = i + 1
        end
    end
    rebinned = BinGrid(grid.low[starts], grid.high[stops])
    projection = sparse(destinations, collect(1:length(grid)), ones(length(grid)),
                        length(rebinned), length(grid))
    return rebinned, projection
end

"""
    rebin_detector_grid(aligned::DetectorAlignment, width)

Apply one map of `width` consecutive aligned bins to every observation.
Each geometric segment starts a new group and keeps any short remainder.
Masks and sensitivity do not change the grouping boundaries. Use
`channels_per_bin` and each member's `coverage` to identify short groups
and bins with incomplete measurement coverage.
"""
function rebin_detector_grid(aligned::DetectorAlignment, width::Integer)
    width > 0 || throw(ArgumentError("detector rebin width must be positive"))
    width == 1 && return aligned
    grid, projection = _detector_rebin_map(aligned.grid, width)
    members = [_move_plot_member(member, grid, aligned.coordinate, projection) for member in aligned.members]
    channel_counts = Int.(projection * aligned.channels_per_bin)
    return DetectorAlignment(grid, aligned.coordinate, members, channel_counts)
end

function _plot_rebin(members, factor, background)
    factor == 1 && return members
    base = first(members)
    usable = _display_coverage(members, background)
    if !isnothing(base.weights)
        usable .&= _display_weights(members, background) .> 0
    end
    grid, projection = _detector_rebin_map(base.grid, factor; usable)
    return [_move_plot_member(member, grid, base.coordinate, projection) for member in members]
end

function _plot_coefficients(members, normalization, combine)
    n = length(members)
    if normalization == :counts
        combine in (:exposure, :mean_exposure) &&
            throw(ArgumentError("exposure combination requires a rate normalization"))
        return fill(combine == :mean ? 1 / n : 1.0, n)
    end
    exposures = [member.exposure for member in members]
    all(x -> isfinite(x) && x > 0, exposures) ||
        throw(ArgumentError("rate plots require a positive PHA exposure for each observation"))
    if combine in (:exposure, :mean_exposure)
        return fill((combine == :exposure ? 1.0 : n) / sum(exposures), n)
    end
    return (combine == :mean ? 1 / n : 1.0) ./ exposures
end

function _display_counts(member, background)
    off = member.background
    background == :only && isnothing(off) &&
        return zeros(length(member.grid)), spzeros(length(member.grid), length(member.grid)), nothing
    isnothing(off) && return member.counts, _display_covariance(member), member.model
    scaled, covariance = _display_background(member, off)
    if background == :only
        return scaled, covariance, nothing
    elseif background == :subtract
        return member.counts - scaled, _display_covariance(member) + covariance, member.model
    end
    model = isnothing(member.model) ? nothing : member.model + scaled
    return member.counts, _display_covariance(member), model
end

function _make_plot_curve(grid, counts, covariance, multiplier, valid, label, fractional;
                          offset = 0.0, weights = nothing)
    values = ifelse.(valid, counts .* multiplier .+ offset, NaN)
    errors, transformed = if isnothing(covariance)
        nothing, nothing
    else
        scaling = spdiagm(0 => ifelse.(valid, multiplier, 0.0))
        transformed = scaling * covariance * scaling
        ifelse.(valid, sqrt.(max.(0.0, diag(transformed))), NaN), transformed
    end
    return PlotCurve(grid, values, errors, transformed, BitVector(valid), label, fractional, weights)
end

function _flux_multiplier(grid, xaxis, flux_unit, power, power_scale)
    weighting = _power_weights(grid, power, power_scale)
    flux_unit == :photons && return weighting
    conversion = if xaxis == :wavelength
        KEV_TO_ERG * HC_KEV_ANGSTROM
    elseif xaxis == :frequency
        KEV_TO_ERG / HZ_PER_KEV
    else
        KEV_TO_ERG
    end
    return conversion .* weighting
end

function _display_wavelength_widths(grid, coordinate)
    coordinate == :wavelength && return _widths(grid)
    energy, _ = _convert_plot_grid(grid, coordinate, :energy)
    # A detector interval starting at zero energy has an infinite wavelength span.
    return HC_KEV_ANGSTROM .* (_widths(energy) ./ energy.low ./ energy.high)
end

function _display_run(members, opts)
    base = first(members)
    grid, order = _convert_plot_grid(base.grid, base.coordinate, opts.xaxis)
    n = length(grid)
    covered = _display_coverage(members, opts.background)[order]
    unfolding = opts.kind == :unfold
    coefficients = unfolding ? ones(length(members)) :
        _plot_coefficients(members, opts.normalization, opts.combine)
    counts, covariance = zeros(n), spzeros(n, n)
    prediction = opts.show_model && !isnothing(base.model) && opts.background != :only ? zeros(n) : nothing
    for (member, coefficient) in zip(members, coefficients)
        values, cov, model = _display_counts(member, opts.background)
        counts .+= coefficient .* values
        covariance += coefficient^2 * cov
        if !isnothing(prediction)
            prediction .+= coefficient .* model
        end
    end
    valid = covered
    weights = nothing
    multiplication = if unfolding
        wavelength_width = _display_wavelength_widths(base.grid, base.coordinate)[order]
        weights = _display_weights(members, opts.background)[order]
        valid = covered .& isfinite.(weights) .& (weights .> 0) .&
            isfinite.(wavelength_width) .& (wavelength_width .> 0)
        if opts.combine == :none && !any(valid)
            throw(ArgumentError("the selected bins have no finite positive response sensitivity"))
        end
        multiplier = _flux_multiplier(grid, opts.xaxis, opts.flux_unit, opts.power, opts.power_scale)
        ifelse.(valid, wavelength_width, 0.0) .* multiplier ./ _widths(grid) ./ ifelse.(valid, weights, 1.0)
    else
        multiplier = _power_weights(grid, opts.power, opts.power_scale)
        opts.normalization == :rate_density ? multiplier ./ _widths(grid) : multiplier
    end
    multiplication .*= opts.scale
    fractional = any(member -> member.fractional, members)
    label = _plot_label(members)
    curve = _make_plot_curve(grid, counts[order], covariance[order, order], multiplication,
                             valid, label, fractional; offset = opts.offset, weights)
    model = if !isnothing(prediction)
        _make_plot_curve(grid, prediction[order], nothing, multiplication,
                         valid, label, fractional; offset = opts.offset)
    end
    return curve, model
end

function _source_plot_curve(source, data_curve, opts)
    energy, values = source.grid, source.values
    if opts.xaxis == :wavelength && iszero(first(energy.low))
        # The integrated source bin starting at zero has no finite wavelength span.
        length(energy) == 1 && return nothing
        energy = BinGrid(energy.low[2:end], energy.high[2:end])
        values = view(values, 2:length(values))
    end
    grid, order = _convert_plot_grid(energy, :energy, opts.xaxis)
    # Draw only source bins wholly inside a run of valid detector bins.
    bounds = data_curve.grid
    runs = Tuple{Float64,Float64}[]
    for i in eachindex(bounds.low)
        data_curve.valid[i] || continue
        if !isempty(runs) && _roundtrip_edge(last(runs)[2], bounds.low[i])
            runs[end] = (last(runs)[1], bounds.high[i])
        else
            push!(runs, (bounds.low[i], bounds.high[i]))
        end
    end
    valid = falses(length(grid))
    j = 1
    for i in eachindex(grid.low)
        lo, hi = grid.low[i], grid.high[i]
        while j <= length(runs) && runs[j][2] < hi && !_roundtrip_edge(runs[j][2], hi)
            j += 1
        end
        j > length(runs) && break
        valid[i] = runs[j][1] <= lo || _roundtrip_edge(runs[j][1], lo)
    end
    multiplier = opts.scale .* _flux_multiplier(grid, opts.xaxis, opts.flux_unit, opts.power, opts.power_scale) ./
        _widths(grid)
    return _make_plot_curve(grid, values[order], nothing, multiplier, valid,
                            data_curve.label, false; offset = opts.offset)
end

function _plot_labels(opts, statistic, res, fractional)
    xlabel, unit, symbol = if opts.xaxis == :energy
        "Energy (keV)", "keV", "E"
    elseif opts.xaxis == :wavelength
        "Wavelength (Å)", "Å", "λ"
    else
        "Frequency (Hz)", "Hz", "ν"
    end
    exponent = opts.power - 1
    ylabel = if opts.kind == :unfold && opts.flux_unit == :photons
        "Photon flux density (photons cm⁻² s⁻¹ $(unit)⁻¹)"
    elseif opts.kind == :unfold
        energy_exponent = opts.xaxis == :wavelength ? exponent + 1 : exponent - 1
        exponent = energy_exponent
        "Energy flux density (erg cm⁻² s⁻¹ $(unit)⁻¹)"
    elseif opts.normalization == :rate_density
        "Count rate density (counts s⁻¹ $(unit)⁻¹)"
    elseif opts.normalization == :rate
        "Count rate (counts s⁻¹)"
    else
        "Counts per bin"
    end
    if opts.kind == :unfold && opts.flux_unit == :ergs && exponent == 1
        ylabel = "$symbol F_$symbol (erg cm⁻² s⁻¹)"
    elseif exponent != 0
        ylabel = "$symbol^$exponent × $ylabel"
    end
    label = if res == 0
        ""
    elseif mod1(res, 3) == 3
        "Data / model"
    elseif statistic == :chi2
        mod1(res, 3) == 1 ? "Residual (σ)" : "Signed χ²"
    else
        stat = statistic == :wstat ? "W" : "C"
        prefix = mod1(res, 3) == 1 ? "Signed √Δ$stat" : "Signed Δ$stat"
        fractional ? prefix * " (rebinned diagnostic)" : prefix
    end
    return xlabel, ylabel, label
end

"""
    plot_curves(input; kind=:data, xaxis=:energy, combine=:none, rebin=nothing, ...)

Prepare detector-bin curves without loading a graphics backend. Pass a
SpectralData, GridMatch, prepared joint/summed dataset, or SpectralFitting fit
result. Use `kind=:counts` for counts per bin and `kind=:unfold` for
response-corrected flux. Pass `model` to overlay a source. For individual
native plots, `groupings` applies detector plans. For pooled plots, `rebin`
groups consecutive bins of the common detector grid. With `rebin=nothing`,
a pooled joint dataset or fit result uses the common width when every member
was grouped with the same `:width` target, and one bin otherwise. Pooled
joint plots project the original selected channels onto the shared detector
grid before rebinning. Fit results supply parameter values.
"""
function plot_curves(
    input; kind::Symbol = :data, xaxis::Symbol = :energy, normalization::Symbol = :rate_density,
    combine::Symbol = :none, matching_coordinate = nothing, reference = nothing,
    groupings = nothing, rebin::Union{Nothing,Integer} = nothing, background::Symbol = :subtract,
    model = nothing, index::Integer = 1, res::Integer = 0, residual_stat::Symbol = :auto,
    show_model::Bool = true, model_display::Symbol = :convolved, flux_unit::Symbol = :photons,
    power = nothing, power_scale::Symbol = :arithmetic, scale::Real = 1.0, offset::Real = 0.0,
)
    kind in (:data, :counts, :unfold) || throw(ArgumentError("kind must be :data, :counts, or :unfold"))
    xaxis in (:energy, :wavelength, :frequency) || throw(ArgumentError("unknown display coordinate"))
    _check_matching_coordinate(matching_coordinate)
    normalization in (:counts, :rate, :rate_density) || throw(ArgumentError("unknown count normalization"))
    combine in (:none, :sum, :mean, :exposure, :mean_exposure) ||
        throw(ArgumentError("unknown combination mode"))
    background in (:subtract, :include, :only) || throw(ArgumentError("unknown background view"))
    model_display in (:convolved, :source) || throw(ArgumentError("unknown unfolded model display"))
    flux_unit in (:photons, :ergs) || throw(ArgumentError("flux_unit must be :photons or :ergs"))
    power_scale in (:arithmetic, :geometric, :powerlaw) || throw(ArgumentError("unknown power weighting"))
    0 <= res <= 6 || throw(ArgumentError("res must be between 0 and 6"))
    isnothing(rebin) || rebin > 0 || throw(ArgumentError("rebin must be positive"))
    isfinite(scale) && scale > 0 && isfinite(offset) ||
        throw(ArgumentError("scale must be positive and finite, and offset must be finite"))
    kind == :counts && (normalization = :counts)
    unfolding = kind == :unfold
    if unfolding && !(combine in (:none, :sum))
        throw(ArgumentError("unfolded spectra combine by pooling counts and response weights"))
    end
    if isnothing(power)
        power = unfolding && flux_unit == :ergs && xaxis != :wavelength ? 3 : 1
    end
    power isa Integer && 0 <= power <= 3 || throw(ArgumentError("power must be an integer from 0 to 3"))
    data, source_model, extension, fit_stat = _resolve_plot_input(
        input, model, index, (show_model && background != :only) || res != 0,
    )
    res > 0 && isnothing(source_model) && throw(ArgumentError("residuals require a source model or a fit result"))
    pooling = combine != :none || data isa SummedDataset
    if isnothing(rebin)
        rebin = pooling && data isa JointDataset ? data.display_rebin : 1
    end
    statistic = _plot_statistic(residual_stat, fit_stat)
    fit_residuals = pooling && data isa JointDataset && !isnothing(data.native_members) &&
        res > 0 && mod1(res, 3) != 3 && statistic in (:cash, :wstat)
    inputs = _read_plot_inputs(data, source_model, extension, fit_stat; groupings, pooling,
                               reference, unfold = unfolding, read_background = background != :include)
    # The data panel can use native channels while Poisson residuals use the fit bins.
    residual_inputs = if fit_residuals
        [_read_plot_member(member, :energy, inputs.source.values, "$(data.name) [$i]"; unfold = false)
         for (i, member) in enumerate(data.members)]
    else
        inputs.members
    end
    groups, residual_groups, fit_groups = if pooling
        if inputs.summed && combine == :none
            # The detector overlap matrices on the fitted sum define the physical view.
            combine = normalization == :counts || unfolding ? :sum : :exposure
        end
        aligned = rebin_detector_grid(_align_plot_inputs(inputs, matching_coordinate), rebin)
        residuals = fit_residuals ? _align_fit_residuals(residual_inputs, aligned) :
            aligned.members
        [aligned.members], [residuals], [residual_inputs]
    else
        individual = [_plot_rebin([member], rebin, background) for member in inputs.members]
        individual, individual, [[member] for member in residual_inputs]
    end

    opts = (; kind, xaxis, normalization, combine, background, show_model, flux_unit,
            power, power_scale, scale = Float64(scale), offset = Float64(offset))
    curves, models, residuals = PlotCurve[], PlotCurve[], PlotCurve[]
    model_data_indices = Int[]
    if res != 0 && mod1(res, 3) != 3 && statistic == :wstat &&
            all(m -> isnothing(m.background), Iterators.flatten(residual_groups))
        throw(ArgumentError("W-stat residuals require measured off-region counts"))
    end
    for (group, residual_group, fit_group) in zip(groups, residual_groups, fit_groups)
        curve, folded = _display_run(group, opts)
        push!(curves, curve)
        if !isnothing(folded)
            displayed = unfolding && model_display == :source ?
                _source_plot_curve(inputs.source, curve, opts) : folded
            if !isnothing(displayed)
                push!(models, displayed)
                push!(model_data_indices, length(curves))
            end
        end
        if res in 1:3
            append!(residuals, [_residual_curve([member], [fit_member], xaxis, res, statistic, background)
                                for (member, fit_member) in zip(residual_group, fit_group)])
        elseif res != 0
            push!(residuals, _residual_curve(residual_group, fit_group, xaxis, res, statistic, background))
        end
    end
    xlabel, ylabel, residual_label = _plot_labels(opts, statistic, res, any(c -> c.fractional, residuals))
    baseline = res > 0 && mod1(res, 3) == 3 ? 1.0 : 0.0
    return SpectrumPlot(curves, models, residuals, xlabel, ylabel, residual_label, baseline,
                        model_data_indices)
end

function _render_plot(plot; kwargs...)
    throw(ArgumentError("load CairoMakie to render spectra, or use plot_curves for the numerical curves"))
end

function _plot(
    input, kind; figure = nothing, axes = nothing, xscale = nothing, yscale = nothing,
    color = nothing, linewidth = 1.5, markersize = 0, errorbars::Bool = true, legend::Bool = false,
    data_style = (;), model_style = (;),
    kwargs...,
)
    plot = plot_curves(input; kind, kwargs...)
    return _render_plot(plot; figure, axes, xscale, yscale, color, linewidth, markersize, errorbars,
                        legend, data_style, model_style)
end

"""Render a rate-density spectrum or a caller-selected count normalization."""
plot_data(input; kwargs...) = _plot(input, :data; kwargs...)

"""Render counts per detector bin, with optional ISIS-style weighting."""
plot_counts(input; kwargs...) = _plot(input, :counts; kwargs...)

"""Render a fit result, optionally adding an ISIS-style residual panel."""
plot_fit(result::Union{SF.FitResult,SF.FitResultSlice}; kwargs...) = _plot(result, :data; kwargs...)

"""Render response-corrected photon or energy flux without requiring a fit."""
plot_unfold(input; kwargs...) = _plot(input, :unfold; kwargs...)
