"""
    BinGrid(low, high)
    BinGrid(edges)

Increasing, nonoverlapping bins. Separate lower and upper boundaries allow
gaps. Use keV for incident grids and the chosen detector coordinate for sums.
"""
struct BinGrid
    low::Vector{Float64}
    high::Vector{Float64}

    function BinGrid(low::AbstractVector{<:Real}, high::AbstractVector{<:Real})
        lo, hi = collect(Float64, low), collect(Float64, high)
        length(lo) == length(hi) && !isempty(lo) ||
            throw(ArgumentError("provide equally sized, nonempty lower and upper bin edges"))
        for i in eachindex(lo)
            isfinite(lo[i]) && isfinite(hi[i]) && 0 <= lo[i] < hi[i] ||
                throw(ArgumentError("bin edges must be finite and satisfy 0 ≤ low < high"))
            i == 1 || hi[i - 1] <= lo[i] || throw(ArgumentError("bins must increase without overlap"))
        end
        return new(lo, hi)
    end
end

function BinGrid(edges::AbstractVector{<:Real})
    length(edges) >= 2 || throw(ArgumentError("an edge grid requires at least two edges"))
    return BinGrid(edges[begin:(end - 1)], edges[(begin + 1):end])
end

Base.length(grid::BinGrid) = length(grid.low)
_bin_grid(grid::BinGrid) = BinGrid(grid.low, grid.high)
_bin_grid(edges::AbstractVector{<:Real}) = BinGrid(edges)

const HC_KEV_ANGSTROM = 12.398419843320026
const EDGE_RTOL = 16 * eps(Float64)

_roundtrip_edge(a, b) = abs(a - b) <= EDGE_RTOL * max(abs(a), abs(b))

function _edge_index(edges, value)
    i = searchsortedfirst(edges, value)
    i = min(i, length(edges))
    if i > 1 && abs(edges[i - 1] - value) < abs(edges[i] - value)
        i -= 1
    end
    _roundtrip_edge(edges[i], value) ||
        throw(ArgumentError("incident edge $value is absent from the shared model grid"))
    return i
end

# OGIP edges can retain Float32 rounding after the reader widens them to Float64.
function _response_edge_matches(rmf_edge, arf_edge, width_tolerance)
    precision_tolerance = eps(Float32) * max(abs(rmf_edge), abs(arf_edge))
    return abs(rmf_edge - arf_edge) <= min(precision_tolerance, width_tolerance)
end

function _incident_grid(data::_DetectorData)
    rmf = data.response
    grid = BinGrid(rmf.bins_low, rmf.bins_high)
    size(rmf.matrix, 2) == length(grid) ||
        throw(DimensionMismatch("response columns must match the incident grid"))
    arf = data.ancillary
    if !isnothing(arf)
        length(arf.effective_area) == length(arf.bins_low) == length(arf.bins_high) == length(grid) ||
            throw(DimensionMismatch("ARF and RMF must have the same number of incident bins"))
        for i in eachindex(grid.low)
            lo, hi = grid.low[i], grid.high[i]
            arf_lo, arf_hi = arf.bins_low[i], arf.bins_high[i]
            # A rounding allowance must still be small compared with a narrow RMF bin.
            width_tolerance = 0.001 * (hi - lo)
            if !_response_edge_matches(lo, arf_lo, width_tolerance) ||
               !_response_edge_matches(hi, arf_hi, width_tolerance)
                throw(ArgumentError(
                    "ARF and RMF incident-energy boundaries differ within a dataset at bin $i " *
                    "(ARF [$arf_lo, $arf_hi] keV, RMF [$lo, $hi] keV)",
                ))
            end
        end
        all(x -> isfinite(x) && x >= 0, arf.effective_area) ||
            throw(ArgumentError("ARF effective areas must be finite and nonnegative"))
    end
    return grid
end

function _detector_energy_grid(low, high)
    length(low) == length(high) || throw(DimensionMismatch("detector boundary arrays differ in length"))
    lo = collect(Float64, low)
    for i in 2:length(lo)
        # FITS bounds can differ by roundoff at a nominally shared edge.
        if high[i - 1] > lo[i] && _roundtrip_edge(high[i - 1], lo[i])
            lo[i] = high[i - 1]
        end
    end
    return BinGrid(lo, high)
end

function _original_detector_grid(data::_DetectorData)
    response = data.response
    low, high = response.channel_bins_low, response.channel_bins_high
    length(low) == length(high) == size(response.matrix, 1) == length(response.channels) ||
        throw(DimensionMismatch("response channel arrays differ in length"))
    allunique(response.channels) || throw(ArgumentError("duplicate response channel labels"))
    order = sortperm(low)
    return _detector_energy_grid(low[order], high[order])
end

"""Matched incident grids, original RMF detector grids, and a shared display target."""
struct GridMatch{D<:Tuple}
    datasets::D
    model_edges::Vector{Float64}
    native_grids::Vector{BinGrid}
    projections::Vector{Vector{UnitRange{Int}}}
    reference::Int
    detector_grids::Vector{BinGrid}
    detector_target::BinGrid
    detector_coordinate::Symbol
end

function GridMatch{D}(datasets, model_edges, native_grids, projections, reference,
                      detector_grids = BinGrid[_original_detector_grid(data) for data in datasets]) where {D<:Tuple}
    return GridMatch{D}(datasets, model_edges, native_grids, projections, reference,
                        detector_grids, detector_grids[reference], :energy)
end

GridMatch(datasets::D, model_edges, native_grids, projections, reference, detector_grids...) where {D<:Tuple} =
    GridMatch{D}(datasets, model_edges, native_grids, projections, reference, detector_grids...)

"""
    match_dataset_grids(datasets; grid=nothing, reference=1,
                        detector_grid=nothing, detector_coordinate=:energy)

Build a common incident model grid in keV. By default it contains every native
RMF input edge. A supplied contiguous grid must include all these boundaries.
The full reference RMF detector grid supplies the ungrouped display target.
Pass `detector_grid` as a `BinGrid` or an edge vector to override that target,
in keV (`detector_coordinate=:energy`) or Å (`:wavelength`). Inspect the
resolved display target with `detector_grid(match)`.
"""
function match_dataset_grids(
    datasets::Union{Tuple,AbstractVector}; grid = nothing, reference::Integer = 1,
    detector_grid = nothing, detector_coordinate::Symbol = :energy,
)
    members = Tuple(datasets)
    !isempty(members) && all(data -> data isa _DetectorData, members) ||
        throw(ArgumentError("provide one or more SpectralFitting SpectralData objects"))
    length(IdDict(_loaded_data(data) => nothing for data in members)) == length(members) ||
        throw(ArgumentError("a dataset cannot appear twice in a match"))
    1 <= reference <= length(members) || throw(ArgumentError("reference must index a matched dataset"))
    detector_coordinate in (:energy, :wavelength) ||
        throw(ArgumentError("detector_coordinate must be :energy (keV) or :wavelength (Å)"))
    native = BinGrid[_incident_grid(data) for data in members]
    edges = if isnothing(grid)
        sort!(unique!(reduce(vcat, (vcat(g.low, g.high) for g in native))))
    else
        supplied = _bin_grid(grid)
        supplied.low[2:end] == supplied.high[1:(end - 1)] ||
            throw(ArgumentError("the shared model grid must be contiguous"))
        vcat(supplied.low, last(supplied.high))
    end
    projections = map(native) do g
        starts = [_edge_index(edges, edge) for edge in g.low]
        stops = [_edge_index(edges, edge) - 1 for edge in g.high]
        all(starts .<= stops) || throw(ArgumentError("a native incident bin collapsed on the shared grid"))
        [start:stop for (start, stop) in zip(starts, stops)]
    end
    detectors = BinGrid[_original_detector_grid(data) for data in members]
    if isnothing(detector_grid)
        return GridMatch(members, edges, native, projections, Int(reference), detectors)
    end
    target = _bin_grid(detector_grid)
    if detector_coordinate == :wavelength && iszero(first(target.low))
        throw(ArgumentError("a wavelength detector grid requires positive boundaries"))
    end
    return GridMatch(members, edges, native, projections, Int(reference),
                     detectors, target, detector_coordinate)
end

match_dataset_grids(first::_DetectorData, rest::_DetectorData...; kwargs...) =
    match_dataset_grids((first, rest...); kwargs...)

"""
    overlap_projection(source, target)

Sparse map from source-bin integrals to target-bin integrals, assuming constant
density within each source bin. Bins and overlaps use the same coordinate.
The map crops at target boundaries and leaves gaps without extrapolation.
"""
function overlap_projection(source::BinGrid, target::BinGrid)
    rows, cols, weights = Int[], Int[], Float64[]
    i, j = 1, 1
    while i <= length(source) && j <= length(target)
        lo = max(source.low[i], target.low[j])
        hi = min(source.high[i], target.high[j])
        if hi > lo && !_roundtrip_edge(lo, hi)
            width = source.high[i] - source.low[i]
            weight = _roundtrip_edge(lo, source.low[i]) && _roundtrip_edge(hi, source.high[i]) ?
                1.0 : (hi - lo) / width
            push!(rows, j)
            push!(cols, i)
            push!(weights, weight)
        end
        if source.high[i] <= target.high[j]
            i += 1
        else
            j += 1
        end
    end
    return sparse(rows, cols, weights, length(target), length(source))
end

function _detector_grid(low, high, coordinate)
    energy = _detector_energy_grid(low, high)
    if coordinate == :energy
        return energy, false
    end
    all(>(0), energy.low) || throw(ArgumentError("wavelength matching requires positive EBOUNDS; use coordinate=:energy"))
    return BinGrid(reverse(HC_KEV_ANGSTROM ./ energy.high), reverse(HC_KEV_ANGSTROM ./ energy.low)), true
end
