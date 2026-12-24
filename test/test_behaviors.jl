@testset "elastic" begin
    b = ConnectorBehavior(elastic = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
    q = SVector(0.1, -0.2, 0.3, 0.4, -0.5, 0.6)
    Q, C, st = connector_response(b, q, initial_state(b))
    @test Q == b.elastic .* q
    @test C == Diagonal(b.elastic)
    @test st == ()
end

h = TabularHardening(FAST_F, FAST_P)
fastb = ConnectorBehavior(elastic = (FAST_K1, FAST_K2, FAST_K1, 0, 0, 0), plastic = CoupledPlasticity((1, 3), h))

@testset "hand values (example screw fastener)" begin
    @test FAST_F[1] / FAST_K1 ≈ 0.0071388 atol = 1e-7                       # yield slip
    # independent hand calculation
    H1 = (FAST_F[2] - FAST_F[1]) / (FAST_P[2] - FAST_P[1])
    δ = 0.02
    Δγ = (FAST_K1 * δ - FAST_F[1]) / (FAST_K1 + H1)
    F1 = FAST_F[1] + H1 * Δγ
    C11 = FAST_K1 * H1 / (FAST_K1 + H1)
    C33 = FAST_K1 * (1 - FAST_K1 * Δγ / (FAST_K1 * δ))
    @test H1 ≈ 5751.8 rtol = 1e-4
    @test Δγ ≈ 0.011705 rtol = 1e-4
    @test F1 ≈ 482.90 rtol = 1e-4
    @test C11 ≈ 5234.6 rtol = 1e-4
    @test C33 ≈ 24145 rtol = 1e-4
    @test C33 ≈ 24145 rtol = 1e-4
    Q, C, st = connector_response(fastb, SVector(δ, 0.0, 0.0, 0.0, 0.0, 0.0), initial_state(fastb))
    @test Q[1] ≈ F1 rtol = 1e-9
    @test C[1, 1] ≈ C11 rtol = 1e-9
    @test C[3, 3] ≈ C33 rtol = 1e-9
    @test st[1].p ≈ Δγ rtol = 1e-9
    @test st[1].up[1] ≈ Δγ rtol = 1e-9
    @test st[1].up[2] == 0
end

@testset "cyclic path vs reference spring" begin
    refb = RefConnectorBehavior("ref", FAST_K1, FAST_K2, FAST_K1, FAST_F, FAST_P)
    rng = MersenneTwister(7)
    st = initial_state(fastb); rst = RefSpringState()
    pmax = 0.0
    path = SVector{3,Float64}[]
    for amp in (0.01, 0.03, 0.2, 0.6, 1.2)               # grows beyond the last table point
        for _ in 1:80
            push!(path, SVector(amp * (2rand(rng) - 1), 1e-4 * randn(rng), amp * (2rand(rng) - 1)))
        end
    end
    for δ in path
        Q, C, st2 = connector_response(fastb, SVector(δ..., 0.0, 0.0, 0.0), st)
        F, K, rst2 = Ref_spring_response(refb, δ, rst)
        @test Q[1:3] ≈ F rtol = 1e-13 atol = 1e-12
        @test C[1:3, 1:3] ≈ K rtol = 1e-12 atol = 1e-9
        @test st2[1].p ≈ rst2.p rtol = 1e-13 atol = 1e-15
        @test st2[1].up ≈ rst2.δp rtol = 1e-13 atol = 1e-15
        st = st2; rst = rst2                               # commit
        pmax = max(pmax, st[1].p)
    end
    @test pmax > FAST_P[end]                               # beyond-table plateau visited
    @test pmax > FAST_P[2]                                 # softening branch visited
end

@testset "anisotropic coupled group" begin
    ha = TabularHardening([100.0, 150.0, 120.0], [0.0, 0.2, 0.5])
    b = ConnectorBehavior(elastic = (1000.0, 0, 4000.0, 0, 0, 0),
                          plastic = CoupledPlasticity((1, 3), ha; scale = (1.0, 2.0)))
    st = initial_state(b)
    for q in (SVector(0.15, 0, 0.05, 0, 0, 0), SVector(0.20, 0, -0.04, 0, 0, 0))
        Q, C, st2 = connector_response(b, q, st)
        Fy, _ = yield_force(ha, st2[1].p)
        @test sqrt((Q[1] / 1.0)^2 + (Q[3] / 2.0)^2) ≈ Fy rtol = 1e-9     # on the yield surface
        @test C[1:3, 1:3] ≈ C[1:3, 1:3]' atol = 1e-8
        @test C[1, 2] == 0 && C[2, 3] == 0
        # consistent tangent vs central FD of the response (committed state fixed)
        hfd = 1e-6
        Cfd = zeros(2, 2)
        for (a, i) in enumerate((1, 3))
            e = zeros(6); e[i] = hfd
            Qp = connector_response(b, q + SVector{6}(e), st)[1]; Qm = connector_response(b, q - SVector{6}(e), st)[1]
            Cfd[:, a] = (Qp[[1, 3]] - Qm[[1, 3]]) / 2hfd
        end
        @test Cfd ≈ C[[1, 3], [1, 3]] rtol = 1e-6
        st = st2
    end
    # a tangent FD check on the second (non-virgin) state too happened in the loop above
end

@testset "1-D plasticity on component 5" begin
    hh = TabularHardening([10.0, 14.0, 12.0], [0.0, 0.1, 0.3])
    b = ConnectorBehavior(elastic = (0, 0, 0, 0, 500.0, 0), plastic = Plasticity(5, hh))
    st = initial_state(b)
    Q, C, st = connector_response(b, SVector(0.0, 0, 0, 0, 0.05, 0), st)       # Ftr = 25 > 10
    Δγ = (25.0 - 10.0) / (500.0 + 40.0)
    @test Q[5] ≈ 10.0 + 40.0 * Δγ rtol = 1e-10
    @test C[5, 5] ≈ 500.0 * 40.0 / 540.0 rtol = 1e-10
    @test st[1].p ≈ Δγ rtol = 1e-10
    # unload elastically
    Q2, C2, _ = connector_response(b, SVector(0.0, 0, 0, 0, 0.05 - 0.01, 0), st)
    @test Q2[5] ≈ Q[5] - 500.0 * 0.01 rtol = 1e-10
    @test C2[5, 5] == 500.0
    @test all(Q[[1, 2, 3, 4, 6]] .== 0)
end

@testset "constructor guards" begin
    h1 = TabularHardening([10.0, 20.0], [0.0, 1.0])
    @test_throws ArgumentError ConnectorBehavior(elastic = (1.0, 1, 1, 0, 0, 0), plastic = (Plasticity(1, h1), CoupledPlasticity((1, 3), h1)))
    @test_throws ArgumentError ConnectorBehavior(elastic = (0.0, 1, 1, 0, 0, 0), plastic = Plasticity(1, h1))
    soft = TabularHardening([100.0, 50.0], [0.0, 0.1])                 # slope -500
    @test_throws ArgumentError ConnectorBehavior(elastic = (400.0, 1, 1, 0, 0, 0), plastic = Plasticity(1, soft))
    @test_throws ArgumentError ConnectorBehavior(elastic = (500.0, 1, 1, 0, 0, 0), plastic = Plasticity(1, soft))
    @test ConnectorBehavior(elastic = (501.0, 1, 1, 0, 0, 0), plastic = Plasticity(1, soft)) isa ConnectorBehavior
    @test_throws ArgumentError TabularHardening([1.0, 2.0], [0.1, 0.2])
    @test_throws ArgumentError TabularHardening([1.0, 2.0], [0.0, 0.0])
    @test_throws ArgumentError TabularHardening([1.0, -2.0], [0.0, 1.0])
end
