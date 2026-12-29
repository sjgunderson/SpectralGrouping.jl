function response_dataset(
    spec, low, high, incident_low, incident_high, response;
    mask = trues(length(spec.channels)), background = nothing, ancillary = nothing,
)
    rmf = SF.ResponseMatrix(sparse(response), copy(spec.channels), low, high, incident_low, incident_high)
    domain = vcat(incident_low, last(incident_high))
    return SF.SpectralData{Float64,Nothing,Nothing}(
        spec, rmf, background, ancillary, copy(low), copy(high), domain, mask, nothing,
    )
end

@testset "Restore descending detector bounds before masking" begin
    spec = spectrum(11:14, [50, 20, 7, 5]; exposure = 1.0)
    rmf = SF.ResponseMatrix(
        sparse(reshape([13.0, 11, 14, 12, 99], 5, 1)), [13, 11, 14, 12, 99],
        [1.0, 3, 0.5, 2, 5], [1.5, 4, 1, 3, 6], [0.5], [4.0],
    )
    low, high = [3.0, 2, 1, 0.5], [2.0, 1, 0.5, 1]
    data = SF.SpectralData{Float64,Nothing,Nothing}(
        spec, rmf, nothing, nothing, copy(low), high, [0.5, 4.0],
        BitVector([true, true, false, true]), nothing,
    )
    incorrect = deepcopy(data)
    SF.mask_energies!(incorrect, 0.75, 3.5)
    @test incorrect.data_mask == [true, true, false, false]

    @test restore_detector_bounds!(data) === data
    @test data.energy_low == low
    @test data.energy_high == [4.0, 3, 1.5, 1]
    @test data.data_mask == [true, true, false, true]
    @test data.domain == [0.5, 4.0]
    @test rmf.channel_bins_high == [1.5, 4, 1, 3, 6]
    @test rmf.channels == [13, 11, 14, 12, 99]
    SF.mask_energies!(data, 0.75, 3.5)
    @test data.data_mask == [false, true, false, false]
    joint = combine_datasets(match_dataset_grids(data))
    @test joint.counts == [20]
    @test predict_counts(joint, [1.0]) == [12]

    missing = deepcopy(incorrect)
    missing.response.channels[3] = 100
    @test_throws ArgumentError restore_detector_bounds!(missing)
    @test missing.energy_high == high
end

const grid_model_calls = Ref(0)
struct GridTestSource{T} <: SF.AbstractSpectralModel{T,SF.Additive}
    K::T
end

function SF.invoke!(out, edges, ::GridTestSource)
    grid_model_calls[] += 1
    return out .= diff(edges)
end

@testset "Shared incident grid and native joint fit" begin
    arf = SF.AncillaryResponse([1.0, 2], [2.0, 3], [2.0, 3])
    first = response_dataset(
        spectrum(0:2, [11, 100, 17]; exposure = 2.0),
        [1.0, 2, 3], [2.0, 3, 4], [1.0, 2], [2.0, 3], [1.0 0; 0 0; 0.25 1];
        mask = BitVector([true, false, true]), ancillary = arf,
    )
    second = response_dataset(
        spectrum(10:11, [4, 5]; exposure = 3.0, areascale = 0.5),
        [1.0, 2], [2.0, 3], [1.0, 1.5, 2.5], [1.5, 2.5, 3], [1.0 0 0; 0 1 1],
    )
    match = match_dataset_grids(first, second; reference = 2)
    @test match.model_edges == [1, 1.5, 2, 2.5, 3]
    @test match.projections == [[1:2, 3:4], [1:1, 2:3, 4:4]]
    @test_throws ArgumentError match_dataset_grids(first, first)
    @test_throws ArgumentError match_dataset_grids(first, second; grid = [1.0, 2, 3])
    @test match_dataset_grids(first, second; grid = 1.0:0.25:3.0).model_edges == collect(1.0:0.25:3.0)
    joint = combine_datasets(match)
    @test joint.member_ranges == [1:2, 3:4]
    @test joint.counts == [11, 17, 4, 5]
    @test predict_counts(joint, [1.0, 2, 4, 8]) == [12, 75, 1.5, 21]
    @test first.spectrum.data == [11, 100, 17]
    @test first.data_mask == [true, false, true]
    @test nonzeros(first.response.matrix) == [1, 0.25, 1]

    model = GridTestSource(SF.FitParam(2.0))
    problem = SF.FittingProblem(model => joint)
    config = SF.FittingConfig(problem; stat = grid_statistic(joint))
    grid_model_calls[] = 0
    predicted = only(SF.calculate_objective!(config, [2.0]))
    @test grid_model_calls[] == 1
    @test predicted == predict_counts(joint, ones(4))
    derivative = SF.ForwardDiff.derivative(2.0) do norm
        sum(only(SF.calculate_objective!(config, [norm])))
    end
    @test isapprox(derivative, sum(predicted) / 2)

    gapped = response_dataset(
        spectrum([0], [12]; exposure = 1.0),
        [1.0], [4.0], [1.0, 3], [2.0, 4], [1.0 2.0],
    )
    gap_match = match_dataset_grids(gapped)
    @test gap_match.model_edges == [1, 2, 3, 4]
    @test predict_counts(combine_datasets(gap_match), [2.0, 100, 3]) == [8]
    gapped.response.bins_high[1] = 2.5
    @test_throws ArgumentError combine_datasets(gap_match)
end

@testset "FITS precision in ARF and RMF incident edges" begin
    edges = Float64[128.28f0, 128.32f0, 128.36f0]
    area = [2.0, 3.0]
    arf = SF.AncillaryResponse(
        Float64[128.28f0, prevfloat(128.32f0)],
        Float64[nextfloat(128.32f0), 128.36f0], copy(area),
    )
    spec = spectrum(0:1, [4, 13]; exposure = 2.0)
    matrix = [1.0 0.0; 0.25 1.0]
    data = response_dataset(
        spec, [1.0, 2.0], [2.0, 3.0], edges[1:2], edges[2:3], matrix;
        ancillary = arf,
    )

    matched = match_dataset_grids(data)
    @test matched.model_edges == edges
    @test predict_counts(combine_datasets(matched), [1.0, 2.0]) == [4.0, 13.0]
    @test arf.bins_low[2] == Float64(prevfloat(128.32f0))
    @test arf.bins_high[1] == Float64(nextfloat(128.32f0))
    @test arf.effective_area == area
    @test_throws ArgumentError match_dataset_grids(data; grid = [edges[1], arf.bins_low[2], edges[3]])

    shifted = deepcopy(data)
    shifted.ancillary.bins_low .+= 0.04
    shifted.ancillary.bins_high .+= 0.04
    @test_throws ArgumentError match_dataset_grids(shifted)

    short = deepcopy(data)
    pop!(short.ancillary.bins_low)
    pop!(short.ancillary.bins_high)
    pop!(short.ancillary.effective_area)
    @test_throws DimensionMismatch match_dataset_grids(short)

    narrow_edges = [128.0, 128.0001, 128.0002]
    narrow_arf = SF.AncillaryResponse(
        narrow_edges[1:2], narrow_edges[2:3] .+ Float64(eps(128f0)), copy(area),
    )
    narrow = response_dataset(
        spec, [1.0, 2.0], [2.0, 3.0], narrow_edges[1:2], narrow_edges[2:3], matrix;
        ancillary = narrow_arf,
    )
    @test_throws ArgumentError match_dataset_grids(narrow)
end

@testset "Wavelength sums and full covariance" begin
    poisson = SF.ErrorStatistics.Poisson
    ref = response_dataset(
        spectrum(0:1, [10, 20]; exposure = 1.0, statistics = poisson),
        [1.0, 2], [2.0, 4], [1.0], [4.0], reshape([1.0, 2], 2, 1),
    )
    other = response_dataset(
        spectrum([0], [12]; exposure = 2.0, statistics = poisson),
        [1.0], [4.0], [1.0], [4.0], reshape([3.0], 1, 1),
    )
    match = match_dataset_grids(ref, other)
    combined = combine_datasets(match; mode = :sum)
    @test combined.coordinate == :wavelength
    @test isapprox(combined.grid.low, SpectralGrouping.HC_KEV_ANGSTROM ./ [4, 2])
    @test isapprox(combined.counts, [24, 18])
    @test isapprox(predict_counts(combined, [2.0]), [8, 10])
    @test combined.fractional
    expected_cov = [20.0 0; 0 10] + 12 .* ([1 / 3, 2 / 3] * [1 / 3, 2 / 3]')
    @test isapprox(Matrix(combined.covariance), expected_cov)
    @test grid_statistic(combined) isa SF.ChiSquared

    problem = SF.FittingProblem(GridTestSource(SF.FitParam(1.0)) => combined)
    stat = grid_statistic(combined)
    config = SF.FittingConfig(problem; stat)
    residual = combined.counts - predict_counts(combined, [3.0])
    expected_chisq = sum(residual .* (expected_cov \ residual))
    @test isapprox(SF.measure_objective!(config, [1.0], 1), expected_chisq)
    @test_throws ArgumentError SF.FittingConfig(problem; stat = SF.Cash())

    exact = combine_datasets(match; mode = :sum, grid = [1.0, 4.0], coordinate = :energy)
    @test exact.counts == [42]
    @test only(exact.variance) == 42
    @test !exact.fractional
    cstat = grid_statistic(exact)
    @test SF.measure(cstat, exact.counts, [42.0], nothing) == 0
    @test SF.measure(cstat, [40.0], exact.counts, nothing) > 0

    singular = combine_datasets(match_dataset_grids(other); mode = :sum,
                                grid = [1.0, 2, 4], coordinate = :energy)
    @test singular.fractional
    @test_throws ArgumentError SF.preferred_units(singular, grid_statistic(singular))
end

@testset "Use native channels before applying the reference grouping" begin
    ref = response_dataset(
        spectrum(1:4, [1, 2, 3, 4]),
        [1.0, 2, 3, 4], [2.0, 3, 4, 5], [1.0], [5.0], fill(1.0, 4, 1),
    )
    other = response_dataset(
        spectrum(0:2, [9, 6, 12]),
        [1.0, 2.5, 4], [2.5, 4.0, 5], [1.0], [5.0], fill(1.0, 3, 1),
    )
    plans = (grouping_plan(ref, :width, 2), grouping_plan(other, :width, 2))
    match = match_dataset_grids(ref, other)
    combined = combine_datasets(match; mode = :sum, groupings = plans, coordinate = :energy)
    @test combined.grid.low == [1, 3]
    @test combined.grid.high == [3, 5]
    @test isapprox(combined.counts, [14, 23])
    @test length(combined.members[2].counts) == 3
    joint = combine_datasets(match; groupings = plans)
    @test joint.counts == [3, 7, 15, 12]
    @test occursin("combined with 4 bins from 2 datasets", repr(MIME"text/plain"(), joint))
    @test occursin("combined with 2 bins from 2 datasets", repr(MIME"text/plain"(), combined))

    rebin = overlap_projection(BinGrid([1.0, 3], [2.0, 4]), BinGrid([1.0, 4]))
    @test rebin * [2.0, 3.0] == [5]
end

@testset "Fixed measured backgrounds and zeros in ISIS Cash" begin
    poisson = SF.ErrorStatistics.Poisson
    bkg = spectrum([3, 2, 1], [60, 5, 5]; exposure = 2.0, backscale = 5.0, statistics = poisson)
    on = response_dataset(
        spectrum(1:2, [6, 0]; exposure = 4.0, areascale = 0.5, statistics = poisson),
        [1.0, 2], [2.0, 3], [1.0], [3.0], reshape([1.0, 0], 2, 1);
        background = bkg,
    )
    match = match_dataset_grids(on)
    joint = combine_datasets(match)
    stat = grid_statistic(joint)
    expected = cash_reference(0, 1.0)
    @test isapprox(SF.measure(stat, joint.counts, [5.0, 0.0], joint.variance), expected)
    @test isapprox(SF.measure(stat, [5.0, 0.0], joint.counts, joint.variance), expected)
    problem = SF.FittingProblem(GridTestSource(SF.FitParam(1.25)) => joint)
    config = SF.FittingConfig(problem; stat)
    @test isapprox(SF.measure_objective!(config, [1.25], 1), expected)
    @test_throws ArgumentError combine_datasets(match; mode = :sum)
    @test_throws ArgumentError SF.preferred_units(joint, SF.ChiSquared())

    empty = dataset(spectrum(1:2, [0, 3]; statistics = poisson))
    empty_joint = combine_datasets(match_dataset_grids(empty))
    empty_stat = grid_statistic(empty_joint)
    @test isapprox(SF.measure(empty_stat, empty_joint.counts, [0.0, 3.0], nothing),
                   cash_reference(0, 0.0))
    @test isapprox(SF.measure(empty_stat, empty_joint.counts, [0.0, 0.0], nothing),
                   cash_reference(0, 0.0) + cash_reference(3, 0.0))
    @test isinf(SF.measure(empty_stat, empty_joint.counts, [-1.0, 3.0], nothing))

    # An empty off region contributes zero to the modeled mean, even when
    # the source model underpredicts the observed source-region counts.
    on_only = dataset(spectrum(1:2, [12, 3]); background = spectrum(1:2, [0, 1]))
    joint = combine_datasets(match_dataset_grids(on_only))
    @test isapprox(SF.measure(grid_statistic(joint), joint.counts, [1.0, 2.0], nothing),
                   cash_reference(12, 1.0))
end

@testset "Cash preserves fractional measured counts" begin
    source = [2.25, 4.0, 0.0]
    counts = [1.9999999999963909, 1.9999999999963909, 0.25]
    background = spectrum(1:3, counts ./ 20; units = u"counts / s", exposure = 20.0)
    meg = dataset(spectrum(1:3, source); background)
    heg = dataset(spectrum(1:3, [1, 3, 2]); background = spectrum(1:3, [2, 4, 1]))
    joint = combine_datasets(match_dataset_grids(meg, heg; reference = 1))
    stat = grid_statistic(joint)
    prediction = fill(2.0, 6)
    scaled = vcat((counts ./ 20 .* 20) .* 0.5, [2, 4, 1])
    expected = sum(cash_reference.(vcat(source, [1, 3, 2]), prediction .+ scaled))
    @test SF.statistic_symbol(stat) == "C-stat"
    @test stat.background[joint.counts] == scaled
    @test isapprox(SF.measure(stat, joint.counts, prediction, nothing), expected)
    @test isapprox(SF.measure(stat, prediction, joint.counts, nothing), expected)
end

@testset "Cash accepts count-rate roundoff and preserves measured values" begin
    function joint_with_background(source_counts, background_rates)
        background = spectrum(1:3, background_rates; units = u"counts / s", exposure = 10.0)
        meg = dataset(spectrum(1:3, source_counts); background)
        heg = dataset(spectrum(1:3, [1, 3, 2]); background = spectrum(1:3, [2, 4, 1]))
        return combine_datasets(match_dataset_grids(meg, heg; reference = 1))
    end

    rounded = joint_with_background([0, 2, 4], [0.2, 0.2, 0.4])
    source = [0.0, 2.000000000003609, 4.0]
    rates = [1.9999999999963909, 1.9999999999963909, 3.999999999996391] ./ 10
    joint = joint_with_background(source, rates)
    stat = grid_statistic(joint)
    @test SF.statistic_symbol(stat) == "C-stat"
    @test joint.counts[1:3] == source
    @test stat.background[joint.counts][1:3] == rates .* 10

    prediction = [0.0, 1.0, 2.0, 1.0, 2.0, 3.0]
    expected = SF.measure(grid_statistic(rounded), rounded.counts, prediction, nothing)
    result = SF.measure(stat, joint.counts, prediction, nothing)
    @test isapprox(result, expected; rtol = 1e-10)
    @test SF.measure(stat, prediction, joint.counts, nothing) == result

    fractional_off = joint_with_background([0, 2, 4], [0.2, 0.225, 0.4])
    fractional_on = joint_with_background([0, 2.25, 4], [0.2, 0.2, 0.4])
    @test SF.statistic_symbol(grid_statistic(fractional_off)) == "C-stat"
    @test SF.statistic_symbol(grid_statistic(fractional_on)) == "C-stat"

    raw = dataset(spectrum(1:3, source))
    raw_joint = combine_datasets(match_dataset_grids(raw))
    @test SF.statistic_symbol(grid_statistic(raw_joint)) == "C-stat"
    @test raw_joint.counts == source
    @test combine_datasets(match_dataset_grids(raw); mode = :sum).counts == [0, 2, 4]
    fractional = dataset(spectrum(1:3, [0, 2.25, 4]))
    @test grid_statistic(combine_datasets(match_dataset_grids(fractional))) isa SF.ChiSquared
    @test_throws ArgumentError combine_datasets(match_dataset_grids(fractional); mode = :sum)
end
