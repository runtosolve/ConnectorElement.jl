const CFE = ConnectorElement
@testset "cardan round trip" begin
    rng = MersenneTwister(1)
    for _ in 1:200
        φ = SVector((rand(rng, 3) .- 0.5) .* [2π, 2 * 1.4, 2π]...)
        R = cardan_matrix(φ)
        @test norm(R' * R - I) < 1e-14
        φ2 = cardan_angles(R)
        @test cardan_matrix(φ2) ≈ R atol = 1e-12
        abs(φ[1]) < π && abs(φ[3]) < π && @test φ2 ≈ φ atol = 1e-12
    end
    @test cardan_matrix(SVector(0.0, 0.0, 0.3)) ≈ [cos(0.3) -sin(0.3) 0; sin(0.3) cos(0.3) 0; 0 0 1]
    @test_throws DomainError cardan_angles(cardan_matrix(SVector(0.2, π / 2, 0.1)))
end

@testset "expmap" begin
    rng = MersenneTwister(2)
    for mag in (1e-10, 1e-6, 5e-5, 1e-4, 2e-4, 1e-2, 0.5, 1.0, 2.0)
        v = randn(rng, 3); v *= mag / norm(v)
        R = expmap(SVector{3}(v))
        @test R ≈ exp(Matrix(skewmat(v))) atol = 1e-14
        @test norm(R' * R - I) < 1e-14
    end
    # finite ForwardDiff derivative at the origin and across the branch
    for θ0 in (zeros(3), [1e-6, 0, 0], [0.3, -0.2, 0.5])
        J = ForwardDiff.jacobian(x -> vec(expmap(SVector{3}(x))), θ0)
        @test all(isfinite, J)
        Jfd = hcat((begin
            e = zeros(3); e[i] = 1e-6
            (vec(expmap(SVector{3}(θ0 .+ e))) - vec(expmap(SVector{3}(θ0 .- e)))) / 2e-6
        end for i in 1:3)...)
        @test J ≈ Jfd atol = 1e-8
    end
end
