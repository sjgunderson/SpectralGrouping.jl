# SpectralFitting 0.7.x passes model first in its general optimizer and
# data first in the finalizer. Identify the data by its objective vector.
struct _GridCash <: SF.AbstractStatistic
    background::IdDict{Vector{Float64},Vector{Float64}}
end

SF.statistic_symbol(::_GridCash) = "C-stat"

_has_background(data::JointDataset) = any(member -> !isnothing(member.background), data.members)
_has_systematics(data::AbstractGridDataset) = any(member -> member.has_systematics, data.members)

_uses_cash(data::JointDataset) =
    _has_background(data) || (!_has_systematics(data) && _raw_counts(data.counts))
_uses_cash(data::SummedDataset) = !data.fractional && !_has_systematics(data)

function _cash_background(data::JointDataset)
    background = zeros(length(data.counts))
    for (member, rows) in zip(data.members, data.member_ranges)
        if !isnothing(member.background)
            background[rows] .= _scaled_background_counts(member.background, member.alpha,
                                                          member.background_display)
        end
    end
    all(isfinite, background) || throw(ArgumentError("scaled background counts must be finite"))
    return background
end

_cash_background(data::SummedDataset) = zeros(length(data.counts))

function _grid_cash(datasets)
    background = IdDict{Vector{Float64},Vector{Float64}}()
    for data in datasets
        _uses_cash(data) || throw(ArgumentError("every dataset in a multi-dataset Cash fit must select Cash"))
        haskey(background, data.counts) &&
            throw(ArgumentError("a dataset cannot be registered twice for Cash"))
        background[data.counts] = _cash_background(data)
    end
    return _GridCash(background)
end

"""
    grid_statistic(data)
    grid_statistic(first, second, rest...)

Use ISIS Cash for joint data with measured backgrounds and for raw
background-free count data. Cash adds the fixed, scaled background to the
folded source and evaluates the Poisson deviance on the observed counts.
Background-free data with systematic errors, weighted joint counts, and
fractional sums use chi-squared. A fractional sum uses the full covariance.

For a problem with multiple prepared datasets, all must select Cash. Each
model/data pair keeps its own incident grid and detector bins.
"""
grid_statistic(data::AbstractGridDataset) =
    _uses_cash(data) ? _grid_cash((data,)) : SF.ChiSquared()

grid_statistic(first::AbstractGridDataset, second::AbstractGridDataset, rest::AbstractGridDataset...) =
    _grid_cash((first, second, rest...))

function SF.preferred_units(data::AbstractGridDataset, stat::_GridCash)
    haskey(stat.background, data.counts) ||
        throw(ArgumentError("register this dataset with grid_statistic before fitting"))
    return nothing
end

SF.preferred_units(::SF.AbstractDataset, ::_GridCash) =
    throw(ArgumentError("use the Cash statistic from grid_statistic with its registered datasets"))

function SF.preferred_units(data::AbstractGridDataset, stat::SF.AbstractStatistic)
    if stat isa SF.Cash
        throw(ArgumentError("use stat=grid_statistic(data) for Cash fits on a matched dataset"))
    elseif data isa JointDataset && _has_background(data)
        throw(ArgumentError("joint data with measured backgrounds require stat=grid_statistic(data)"))
    elseif data isa SummedDataset && data.fractional
        stat isa SF.ChiSquared ||
            throw(ArgumentError("fractional counts require covariance-aware ChiSquared()"))
        isnothing(data.whitener) &&
            throw(ArgumentError("the summed covariance is singular; use joint mode or a coarser detector grid"))
        return :whitened_counts
    elseif stat isa SF.ChiSquared
        all(>(0), data.variance) ||
            throw(ArgumentError("chi-squared requires positive variance in every fitted bin"))
    end
    return nothing  # The fit objective is in integrated counts.
end

_isis_cash_observed(observed) = observed > 0 ? observed : 1e-5

function _isis_cash_deviance(observed, expected)
    isfinite(expected) && expected >= 0 || return Inf
    # ISIS cash.c uses 1e-5 for zero observations and DBL_MIN_10_EXP
    # for log(expected) at zero. Negative model means are invalid.
    counts = _isis_cash_observed(observed)
    delta = expected - counts
    if abs(delta) <= 0.5 * counts
        relative = delta / counts
        return 2 * counts * (relative - log1p(relative))
    end
    log_expected = iszero(expected) ? -307.0 : log(expected)
    return 2 * (delta + counts * (log(counts) - log_expected))
end

function SF.measure(stat::_GridCash, first, second, _)
    left = get(stat.background, first, nothing)
    right = get(stat.background, second, nothing)
    if isnothing(left) && isnothing(right)
        throw(ArgumentError("Cash requires a registered dataset's observed count vector"))
    elseif !isnothing(left) && !isnothing(right) && first !== second
        throw(ArgumentError("Cash received two different registered observation vectors"))
    end
    observed, predicted, background = isnothing(left) ? (second, first, right) : (first, second, left)
    length(predicted) == length(observed) || throw(DimensionMismatch("predictions must match the count bins"))
    total = zero(eltype(predicted))
    for i in eachindex(observed)
        total += _isis_cash_deviance(observed[i], predicted[i] + background[i])
    end
    return total
end
