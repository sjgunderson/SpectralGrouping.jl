module SpectralGroupingMakieExt

import Makie
import SpectralGrouping as SG

const SPECTRUM_COLORS = (:steelblue, :darkorange, :seagreen, :mediumpurple, :firebrick)
const CURVE_STYLE_KEYS = (:geometry, :color, :alpha, :linewidth, :linestyle, :marker,
                          :markersize, :errorbars, :errorbar_style, :label)
const ERRORBAR_STYLE_KEYS = (:color, :alpha, :linewidth, :whiskerwidth, :linecap)

_observation_color(color, i) =
    isnothing(color) ? SPECTRUM_COLORS[mod1(i, length(SPECTRUM_COLORS))] : color

function _check_style_keys(style, allowed, name)
    for key in keys(style)
        key in allowed || throw(ArgumentError("unknown key $key in $name"))
    end
end

function _check_style(style, name)
    _check_style_keys(style, CURVE_STYLE_KEYS, name)
    geometry = get(style, :geometry, :histogram)
    geometry isa Symbol && geometry in (:histogram, :points, :line) ||
        throw(ArgumentError("$(name).geometry must be :histogram, :points, or :line"))
    get(style, :errorbars, true) isa Bool ||
        throw(ArgumentError("$(name).errorbars must be true or false"))
    bars = get(style, :errorbar_style, (;))
    bars isa NamedTuple || throw(ArgumentError("$(name).errorbar_style must be a named tuple"))
    _check_style_keys(bars, ERRORBAR_STYLE_KEYS, "$name.errorbar_style")
end

function _style_overrides(style, n, name)
    if style isa NamedTuple
        _check_style(style, name)
        return fill(style, n)
    end
    style isa Union{Tuple,AbstractVector} && length(style) == n && all(s -> s isa NamedTuple, style) ||
        throw(ArgumentError("$name requires a named tuple or one named tuple per displayed data curve ($n)"))
    for overrides in style
        _check_style(overrides, name)
    end
    return collect(style)
end

function _plotscale(scale)
    scale === :linear && return identity
    scale === :log && return log10
    return scale
end

_logscale(scale) = scale === log10 || scale === log || scale === log2

function _set_axis_scale!(ax, dim, scale)
    setting = dim == 1 ? ax.xscale : ax.yscale
    setting[] === scale && return nothing

    if _logscale(scale) && isempty(ax.scene.plots) && minimum(ax.targetlimits[])[dim] <= 0
        limits = Makie.convert_limit_attribute(ax.limits[])
        bounds = something(limits[dim], (nothing, nothing))
        positive = map(bound -> !isnothing(bound) && bound > 0 ? bound : nothing, bounds)
        default_low, default_high = Makie.defaultlimits(scale)
        low = something(positive[1], min(default_low, something(positive[2], default_high) / 10))
        high = something(positive[2], max(default_high, 10 * low))

        # Makie uses the old target limits while the axis has no plots.
        ax.limits[] = Base.setindex(limits, (low, high), dim)
        setting[] = scale
        ax.limits[] = Base.setindex(limits, all(isnothing, positive) ? nothing : positive, dim)
    else
        setting[] = scale
    end
    return nothing
end

function _visible(curve, xscale, yscale)
    good = curve.valid .& isfinite.(curve.y)
    _logscale(xscale) && (good .&= curve.grid.low .> 0)
    _logscale(yscale) && (good .&= curve.y .> 0)
    return good
end

function _curve_path(curve, valid, geometry)
    x, y = Float64[], Float64[]
    grid = curve.grid
    previous = 0
    for i in eachindex(valid)
        valid[i] || continue
        if !iszero(previous) &&
                (previous + 1 != i || !SG._roundtrip_edge(grid.high[previous], grid.low[i]))
            push!(x, NaN)
            push!(y, NaN)
        end
        if geometry == :line
            push!(x, grid.low[i] / 2 + grid.high[i] / 2)
            push!(y, curve.y[i])
        else
            append!(x, (grid.low[i], grid.high[i]))
            append!(y, (curve.y[i], curve.y[i]))
        end
        previous = i
    end
    return x, y
end

function _draw_curve!(ax, curve, style; default_label = curve.label)
    xscale, yscale = ax.xscale[], ax.yscale[]
    valid = _visible(curve, xscale, yscale)
    artists = Any[]
    any(valid) || return artists
    (; geometry, color, alpha, linewidth, linestyle, marker, markersize, errorbars, errorbar_style) = style
    label = something(style.label, default_label)
    if geometry != :points
        x, y = _curve_path(curve, valid, geometry)
        push!(artists, Makie.lines!(ax, x, y; color, alpha, linewidth, linestyle, label))
    end
    center = curve.grid.low ./ 2 .+ curve.grid.high ./ 2
    if geometry == :points || markersize > 0
        size = geometry == :points && markersize == 0 ? 6 : markersize
        attrs = (; color, alpha, markersize = size)
        isnothing(marker) || (attrs = merge(attrs, (; marker)))
        geometry == :points && (attrs = merge(attrs, (; label)))
        push!(artists, Makie.scatter!(ax, center[valid], curve.y[valid]; attrs...))
    end
    if errorbars && !isnothing(curve.error)
        keep = valid .& isfinite.(curve.error)
        _logscale(yscale) && (keep .&= curve.y .- curve.error .> 0)
        if any(keep)
            attrs = merge((; color), errorbar_style)
            push!(artists, Makie.errorbars!(ax, center[keep], curve.y[keep], curve.error[keep]; attrs...))
        end
    end
    return artists
end

function _axes(figure, axes, has_residual, xscale, yscale)
    if isnothing(axes)
        fig = isnothing(figure) ? Makie.Figure() : figure
        top = Makie.Axis(fig[1, 1]; xscale = something(_plotscale(xscale), identity),
                         yscale = something(_plotscale(yscale), identity))
        lower = if has_residual
            ax = Makie.Axis(fig[2, 1]; xscale = top.xscale[])
            Makie.rowsize!(fig.layout, 2, Makie.Auto(false, 0.32))
            Makie.rowgap!(fig.layout, 4)
            ax
        end
        return fig, top, lower
    end
    top = axes.data
    lower = hasproperty(axes, :residual) ? axes.residual : nothing
    top isa Makie.Axis && (isnothing(lower) || lower isa Makie.Axis) ||
        throw(ArgumentError("axes must contain Makie Axis objects"))
    has_residual && isnothing(lower) && throw(ArgumentError("supply axes.residual when res is nonzero"))
    return figure, top, lower
end

function SG._render_plot(
    plot::SG.SpectrumPlot; figure, axes, xscale, yscale, color, linewidth,
    markersize, errorbars, legend, data_style = (;), model_style = (;),
)
    n = length(plot.data)
    data_overrides = _style_overrides(data_style, n, :data_style)
    model_overrides = _style_overrides(model_style, n, :model_style)
    defaults = (; geometry = :histogram, color, alpha = 1.0, linewidth, linestyle = :solid,
                marker = nothing, markersize, errorbars, errorbar_style = (;), label = nothing)
    data_styles = [merge(defaults, (; color = _observation_color(color, i)), overrides)
                   for (i, overrides) in enumerate(data_overrides)]
    model_defaults = merge(defaults, (; linestyle = :dash, markersize = 0, errorbars = false))

    has_residual = !isempty(plot.residuals)
    fig, top, lower = _axes(figure, axes, has_residual, xscale, yscale)
    if !isnothing(axes) && !isnothing(xscale)
        _set_axis_scale!(top, 1, _plotscale(xscale))
    end
    if !isnothing(axes) && !isnothing(yscale)
        _set_axis_scale!(top, 2, _plotscale(yscale))
    end
    top.xlabel = plot.xlabel
    top.ylabel = plot.ylabel
    if has_residual
        _set_axis_scale!(lower, 1, top.xscale[])
        lower.xlabel = plot.xlabel
        lower.ylabel = plot.residual_label
        Makie.linkxaxes!(top, lower)
        Makie.hidexdecorations!(top; ticks = false, grid = false, minorgrid = false, minorticks = false)
        if isempty(lower.scene.plots)
            Makie.hlines!(lower, [plot.residual_baseline]; color = :gray, linestyle = :dash)
        end
    end

    data_artists = [_draw_curve!(top, curve, style) for (curve, style) in zip(plot.data, data_styles)]
    model_artists = [
        _draw_curve!(top, curve,
                     merge(model_defaults, (; color = data_styles[i].color), model_overrides[i]);
                     default_label = curve.label * " model")
        for (curve, i) in zip(plot.model, plot.model_data_indices)
    ]
    residual_artists = map(enumerate(plot.residuals)) do (i, curve)
        overrides = if length(plot.residuals) == n
            style = data_styles[i]
            (; style.color, style.errorbars, style.errorbar_style)
        else
            (; color = _observation_color(color, i))
        end
        _draw_curve!(lower, curve, merge(defaults, overrides))
    end
    legend && (any(!isempty, data_artists) || any(!isempty, model_artists)) && Makie.axislegend(top)
    return (; figure = fig, axes = (; data = top, residual = lower), curves = plot,
            artists = (; data = data_artists, model = model_artists, residual = residual_artists))
end

end
