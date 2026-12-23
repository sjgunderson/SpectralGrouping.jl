function _plot_statistic(requested, fitted)
    if requested == :auto
        fitted isa Union{_GridCash,SF.Cash} && return :cash
        return :chi2
    end
    requested in (:chi2, :cash) ||
        throw(ArgumentError("residual_stat must be :auto, :chi2, or :cash"))
    return requested
end

function _residual_curve(members, xaxis, mode, statistic, background)
    first_member = first(members)
    grid, order = _convert_plot_grid(first_member.grid, first_member.coordinate, xaxis)
    n = length(grid)
    covered = _display_coverage(members, :include)
    ratio = mod1(mode, 3) == 3
    signed_squared = mod1(mode, 3) == 2
    fractional = any(m -> m.fractional, members)

    observed = reduce(+, (m.counts for m in members))
    source = reduce(+, (m.model for m in members))
    variance = reduce(+, (diag(_display_covariance(m)) for m in members))
    estimate = zeros(n)
    for member in members
        off = member.background
        if !isnothing(off)
            scaled, covariance = _display_background(member, off)
            estimate .+= scaled
            variance .+= diag(covariance)
        end
    end

    values = fill(NaN, n)
    error = ratio || (statistic == :chi2 && !signed_squared) ? fill(NaN, n) : nothing
    for i in eachindex(observed)
        covered[i] || continue
        on, signal, off = observed[i], source[i], estimate[i]
        isfinite(signal) || continue
        if ratio
            numerator = background == :include ? on : on - off
            denominator = background == :include ? signal + off : signal
            denominator > 0 || continue
            values[i] = numerator / denominator
            error[i] = sqrt(variance[i]) / denominator
        elseif statistic == :chi2
            variance[i] > 0 || continue
            residual = (on - off - signal) / sqrt(variance[i])
            values[i] = signed_squared ? sign(residual) * residual^2 : residual
            isnothing(error) || (error[i] = 1.0)
        else
            expected = signal + off
            deviance = _isis_cash_deviance(on, expected)
            if isfinite(deviance)
                signed = sign(_isis_cash_observed(on) - expected)
                values[i] = signed * (signed_squared ? deviance : sqrt(max(0.0, deviance)))
            end
        end
    end
    ordered = values[order]
    return PlotCurve(grid, ordered, isnothing(error) ? nothing : error[order], nothing,
                     BitVector(isfinite.(ordered)), _plot_label(members), fractional, nothing)
end
