using Test
using Random
using MRIRadialDelayEstimation
using MRIRadialDelayEstimation: fit_linear_phase, ndgrid

@testset "linear phase fit" begin

    Random.seed!(2468)

    # Phase-difference images p = m·exp(iφ/2), n = m·exp(-iφ/2) with a linear
    # phase φ whose range (several multiples of 2π) forces phase wrapping.
    function phase_pair(sz, p_true, mag; σ=0.02f0)
        grid = ndgrid((range(-0.5, 0.5, n) for n in sz)...)
        φ = p_true[1] .+ sum(p_true[d+1] .* grid[d] for d in eachindex(sz))
        p = ComplexF32.(mag .* cis.(φ ./ 2)) .+ σ .* randn(ComplexF32, sz...)
        n = ComplexF32.(mag .* cis.(-φ ./ 2)) .+ σ .* randn(ComplexF32, sz...)
        return p, n
    end

    # Ellipsoidal support with zero signal (noise only) outside
    function support(sz)
        grid = ndgrid((range(-0.5, 0.5, n) for n in sz)...)
        return Float32.(sum(g .^ 2 for g in grid) .< 0.4^2)
    end

    @testset "weighted fit is robust to phase wrapping ($(length(sz))D)" for (sz, p_true) in (
        ((32, 32, 32), [0.3, 7.0, -12.0, 5.0]),
        ((64, 64),     [-1.0, -9.0, 14.0]),
    )
        p, n = phase_pair(sz, p_true, support(sz))
        @test fit_linear_phase(p, n; phase_fit=:weighted) ≈ p_true atol=0.05
    end

    @testset "masked fit without phase wrapping ($(length(sz))D)" for (sz, p_true) in (
        ((32, 32, 32), [0.3, 1.0, -2.0, 0.5]),
        ((64, 64),     [-0.5, -1.5, 2.0]),
    )
        p, n = phase_pair(sz, p_true, support(sz))
        @test fit_linear_phase(p, n; phase_fit=:masked) ≈ p_true atol=0.05
    end

    @testset "invalid method" begin
        p, n = phase_pair((8, 8), [0.0, 0.0, 0.0], ones(Float32, 8, 8))
        @test_throws ArgumentError fit_linear_phase(p, n; phase_fit=:foo)
    end
end
