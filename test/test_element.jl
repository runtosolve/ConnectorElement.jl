const KINS = (FixedAxes(), SmallRotations(), LargeRotations())
rotz(a) = SMatrix{3,3}(cos(a), sin(a), 0, -sin(a), cos(a), 0, 0, 0, 1)

function logmap(R)                       # rotation vector of R (angle < π)
    c = clamp((tr(R) - 1) / 2, -1, 1); ang = acos(c)
    ang < 1e-12 && return zero(SVector{3,Float64})
    w = SVector(R[3, 2] - R[2, 3], R[1, 3] - R[3, 1], R[2, 1] - R[1, 2])
    return w * (ang / (2 * sin(ang)))
end

b6 = ConnectorBehavior(elastic = (100.0, 200.0, 300.0, 40.0, 50.0, 60.0))
hp = TabularHardening([2.0, 3.0, 2.5], [0.0, 0.05, 0.2])
bpl = ConnectorBehavior(elastic = (100.0, 200.0, 300.0, 40.0, 50.0, 60.0),
                        plastic = (CoupledPlasticity((1, 3), hp), Plasticity(5, TabularHardening([1.0, 1.4], [0.0, 0.1]))))
rng = MersenneTwister(11)
randE(rng) = expmap(SVector{3}(randn(rng, 3)))
dvec(uA, θA, uB, θB) = SVector{12,Float64}(uA..., θA..., uB..., θB...)

@testset "rigid translation" begin
    for kin in KINS
        g = Geom(randn(rng, 3), randE(rng))
        t = randn(rng, 3)
        q, Q, fe, Ke, _ = element_force_tangent(kin, g, b6, dvec(t, zeros(3), t, zeros(3)), initial_state(b6))
        @test norm(q) < 1e-14; @test norm(fe) < 1e-12
    end
end

@testset "finite rigid rotation (LargeRotations)" begin
    for _ in 1:20
        D = randn(rng, 3); E0 = randE(rng)
        ψ = SVector{3}(randn(rng, 3)); ψ *= rand(rng) / norm(ψ)       # |ψ| ≤ 1
        R = expmap(ψ); t = randn(rng, 3)
        uA = t; uB = t + (R - I) * D
        g = Geom(D, E0)
        q, Q, fe, _ = element_force_tangent(LargeRotations(), g, b6, dvec(uA, ψ, uB, ψ), initial_state(b6))
        @test norm(q) < 1e-12; @test norm(fe) < 1e-10
    end
end

@testset "infinitesimal rigid motion (SmallRotations)" begin
    D = randn(rng, 3); XA = randn(rng, 3); ω = randn(rng, 3)
    g = Geom(D, randE(rng))
    q, Q, fe, _ = element_force_tangent(SmallRotations(), g, b6, dvec(cross(ω, XA), ω, cross(ω, XA + D), ω), initial_state(b6))
    @test norm(q) < 1e-13; @test norm(fe) < 1e-11
end

@testset "objectivity (LargeRotations)" begin
    D = randn(rng, 3); XA = randn(rng, 3); E0 = randE(rng)
    g = Geom(D, E0)
    uA = 0.1 * randn(rng, 3); uB = 0.1 * randn(rng, 3)
    θA = 0.4 * randn(rng, 3); θB = θA + 0.3 * randn(rng, 3)
    q0 = relative_motion(LargeRotations(), g, dvec(uA, θA, uB, θB))
    Rr = expmap(SVector{3}(0.7, -0.4, 0.5)); tr_ = randn(rng, 3)
    # superposed rigid motion x -> Rr x + t
    new_u(X, u) = Rr * (X + u) + tr_ - X
    uA2 = new_u(XA, uA); uB2 = new_u(XA + D, uB)
    θA2 = logmap(Rr * expmap(SVector{3}(θA))); θB2 = logmap(Rr * expmap(SVector{3}(θB)))
    q1 = relative_motion(LargeRotations(), g, dvec(uA2, θA2, uB2, θB2))
    @test q1 ≈ q0 atol = 1e-12
    # virtual work of the element forces over the rigid motion vanishes (equilibrium of forces and moments)
    Q = SVector(100 * q0[1], 200 * q0[2], 300 * q0[3], 40 * q0[4], 50 * q0[5], 60 * q0[6])
    _, _, fe, _ = element_force_tangent(LargeRotations(), g, b6, dvec(uA, θA, uB, θB), initial_state(b6))
    # translation of both nodes
    @test norm(fe[1:3] + fe[7:9]) < 1e-12
    # infinitesimal superposed rotation ω about the origin
    ω = SVector(0.3, -0.2, 0.5); ε = 1e-6
    function rigid(ε)
        Rε = expmap(ε * ω)
        nu(X, u) = Rε * (X + u) - X
        dvec(nu(XA, uA), logmap(Rε * expmap(SVector{3}(θA))), nu(XA + D, uB), logmap(Rε * expmap(SVector{3}(θB))))
    end
    δd = (rigid(ε) - rigid(-ε)) / 2ε
    @test abs(dot(fe, δd)) < 1e-8 * norm(fe) * norm(δd)
end

@testset "LargeRotations J(0) equals SmallRotations B" begin
    g = Geom(randn(rng, 3), randE(rng))
    J = ForwardDiff.jacobian(x -> relative_motion(LargeRotations(), g, x), zeros(SVector{12}))
    @test J ≈ ConnectorElement._bmatrix(SmallRotations(), g) atol = 1e-13
    _, _, _, Ke, _ = element_force_tangent(LargeRotations(), g, b6, zeros(SVector{12}), initial_state(b6))
    _, _, _, Kl, _ = element_force_tangent(SmallRotations(), g, b6, zeros(SVector{12}), initial_state(b6))
    @test Ke ≈ Kl atol = 1e-9
end

@testset "hand values" begin
    st = initial_state(b6)
    bk = ConnectorBehavior(elastic = (1000.0, 1000.0, 1000.0, 0, 0, 1000.0))
    for kin in KINS      # coincident nodes, θ_B = (0,0,0.5)
        g = Geom(zeros(3), I)
        q, Q, fe, _ = element_force_tangent(kin, g, bk, dvec(zeros(3), zeros(3), zeros(3), (0, 0, 0.5)), initial_state(bk))
        @test q[6] ≈ 0.5 atol = 1e-14
        @test Q[6] ≈ 500 atol = 1e-11
        @test fe[12] ≈ 500 atol = 1e-11
        @test fe[6] ≈ -500 atol = 1e-11
    end
    # pivot arm
    D = (1.0, 0.0, 0.0); ψ = 0.1; g = Geom(D, I)
    d = dvec(zeros(3), (0, 0, ψ), zeros(3), zeros(3))
    q = relative_motion(LargeRotations(), g, d)
    @test q[1:3] ≈ [cos(ψ) - 1, -sin(ψ), 0] atol = 1e-14
    @test q[4:6] ≈ [0, 0, -ψ] atol = 1e-14
    @test relative_motion(FixedAxes(), g, d)[1:3] ≈ zeros(3) atol = 1e-15
    @test relative_motion(SmallRotations(), g, d)[1:3] ≈ [0, -ψ, 0] atol = 1e-15
    # rotated axes: u_B along e1
    E0 = rotz(π / 6); s = 0.37
    for kin in KINS
        g = Geom((2.0, 1.0, 0.5), E0)
        q, Q, fe, _ = element_force_tangent(kin, g, b6, dvec(zeros(3), zeros(3), s * E0[:, 1], zeros(3)), st)
        @test q ≈ [s, 0, 0, 0, 0, 0] atol = 1e-14
        @test Q ≈ [100s, 0, 0, 0, 0, 0] atol = 1e-12
        @test fe[7:9] ≈ E0[:, 1] * 100s atol = 1e-12
    end
end

@testset "tangent vs finite differences, symmetry, equilibrium" begin
    for kin in (FixedAxes(), SmallRotations(), LargeRotations(), LargeRotations(geometric_stiffness = false)), b in (b6, bpl)
        g = Geom(randn(rng, 3), randE(rng))
        d = SVector{12,Float64}(0.1 * randn(rng, 12))
        st = initial_state(b)
        q, Q, fe, Ke, _ = element_force_tangent(kin, g, b, d, st)
        if b === bpl
            @test any(abs(Q[i]) > 0 for i in 1:6)
        end
        h = 1e-6
        Kfd = zeros(12, 12)
        for j in 1:12
            e = zeros(12); e[j] = h
            fp = element_force_tangent(kin, g, b, d + SVector{12}(e), st)[3]
            fm = element_force_tangent(kin, g, b, d - SVector{12}(e), st)[3]
            Kfd[:, j] = (fp - fm) / 2h
        end
        if kin isa LargeRotations && !kin.geometric_stiffness
            @test norm(Ke - Kfd) / norm(Ke) < 0.2        # tangent without the G term is only approximate
        else
            @test norm(Ke - Kfd) / norm(Ke) < 1e-5
        end
        @test norm(Ke - Ke') / norm(Ke) < 1e-10
        @test norm(fe[1:3] + fe[7:9]) < 1e-10 * norm(fe)                # force equilibrium
        if kin isa SmallRotations                                     # moment balance about the origin, initial positions
            XA = randn(rng, 3); XB = XA + g.D
            M = cross(XA, fe[1:3]) + fe[4:6] + cross(XB, fe[7:9]) + fe[10:12]
            @test norm(M) < 1e-10 * norm(fe)
        end
    end
    # the plastic case really yields
    _, Q, _, _, st2 = element_force_tangent(LargeRotations(), Geom(zeros(3), I), bpl, dvec(zeros(3), zeros(3), (0.2, 0.0, 0.1), zeros(3)), initial_state(bpl))
    @test st2[1].p > 0
end

@testset "translational reduction equals reference spring" begin
    refb = RefConnectorBehavior("ref", FAST_K1, FAST_K2, FAST_K1, FAST_F, FAST_P)
    h = TabularHardening(FAST_F, FAST_P)
    b = ConnectorBehavior(elastic = (FAST_K1, FAST_K2, FAST_K1, 0, 0, 0), plastic = CoupledPlasticity((1, 3), h))
    dofs = reshape(collect(1:12), 12, 1)
    set = ConnectorSet("trans", b, dofs, [(0.0, 0.0, 0.0)], [(0.0, 0.0, 0.0)]; kinematics = FixedAxes())
    @test length(connector_dofs(set, 1)) == 6
    g = Geom(zeros(3), I; cardan = false)
    rst = RefSpringState(); st = initial_state(b)
    rng2 = MersenneTwister(5)
    for i in 1:200
        δ = SVector(0.5 * (2rand(rng2) - 1), 1e-4 * randn(rng2), 0.5 * (2rand(rng2) - 1))
        ua = 0.01 * randn(rng2, 3)
        d = dvec(ua, zeros(3), ua + δ, zeros(3))
        _, _, fe, Ke, st = element_force_tangent(FixedAxes(), g, b, d, st)
        F, K, rst = Ref_spring_response(refb, δ, rst)
        @test fe[1:3] ≈ -F rtol = 1e-13 atol = 1e-11
        @test fe[7:9] ≈ F rtol = 1e-13 atol = 1e-11
        @test Ke[1:3, 1:3] ≈ K rtol = 1e-12 atol = 1e-9
        @test Ke[1:3, 7:9] ≈ -K rtol = 1e-12 atol = 1e-9
        @test all(iszero, Ke[:, 4:6]) && all(iszero, fe[4:6])
    end
end

@testset "commit / restore" begin
    dofs = reshape(collect(1:12), 12, 1)
    set = ConnectorSet("cr", bpl, dofs, [(0.0, 0.0, 0.0)], [(1.0, 0.0, 0.0)])
    K = sparse(repeat(1:12, 12), repeat(1:12, inner = 12), zeros(144)); f = zeros(12)
    run(set, us) = begin
        for u in us
            fill!(K.nzval, 0); fill!(f, 0)
            assemble_connectors!(K, f, set, u); commit_connectors!(set)
        end
        copy(f), copy(set.committed)
    end
    u1 = 0.1 * randn(MersenneTwister(1), 12); u2 = 0.15 * randn(MersenneTwister(2), 12); wild = 5 * randn(MersenneTwister(3), 12)
    f1, c1 = run(set, (u1, u2))
    set2 = ConnectorSet("cr", bpl, dofs, [(0.0, 0.0, 0.0)], [(1.0, 0.0, 0.0)])
    # same path with failed trial evaluations and restores in between
    for u in (u1, u2)
        fill!(K.nzval, 0); fill!(f, 0); assemble_connectors!(K, f, set2, wild); restore_connectors!(set2)
        fill!(K.nzval, 0); fill!(f, 0); assemble_connectors!(K, f, set2, u); commit_connectors!(set2)
    end
    @test set2.committed == c1
    @test set2.Q == set.Q
    # restore idempotent
    restore_connectors!(set2); restore_connectors!(set2)
    @test set2.trial == set2.committed
end

@testset "benchmark" begin
    g = Geom((1.0, 0.5, 0.2), randE(rng))
    d = SVector{12,Float64}(0.05 * randn(rng, 12)); st = initial_state(bpl)
    element_force_tangent(LargeRotations(), g, bpl, d, st)
    n = 20000
    t = @elapsed for _ in 1:n
        element_force_tangent(LargeRotations(), g, bpl, d, st)
    end
    println("LargeRotations element_force_tangent (plastic behaviour): ", round(1e6 * t / n, digits = 2), " µs per connector")
    t2 = @elapsed for _ in 1:n
        element_force_tangent(SmallRotations(), g, bpl, d, st)
    end
    println("SmallRotations element_force_tangent (plastic behaviour): ", round(1e6 * t2 / n, digits = 2), " µs per connector")
    @test t > 0
end
