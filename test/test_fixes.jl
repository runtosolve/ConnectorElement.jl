# Regression tests for bug fixes (cardan wrap, SmallRotations with orientation_b, validation, ...).

rotx(a) = SMatrix{3,3}(1, 0, 0, 0, cos(a), sin(a), 0, -sin(a), cos(a))
dv(uA, θA, uB, θB) = SVector{12,Float64}(uA..., θA..., uB..., θB...)

@testset "LargeRotations: no 2π wrap when the reference Cardan angle is near ±π" begin
    z = zeros(3)
    for (E0b, ax) in ((SMatrix{3,3}(1.0, 0, 0, 0, -1, 0, 0, 0, -1), 1),      # 180° flip about local 1
                      (SMatrix{3,3}(-1.0, 0, 0, 0, -1, 0, 0, 0, 1), 3))      # 180° flip about local 3
        g = Geom(z, I, E0b)
        for s in (1e-3, -1e-3)
            θ = zeros(3); θ[ax] = s
            q = relative_motion(LargeRotations(), g, dv(z, z, z, θ))
            @test q[3 + ax] ≈ s atol = 1e-12
            @test norm(q[[1:3; setdiff(4:6, 3 + ax)]]) < 1e-12
        end
    end
    # derivatives stay finite and consistent near the flip
    g = Geom(z, I, SMatrix{3,3}(1.0, 0, 0, 0, -1, 0, 0, 0, -1))
    J = ForwardDiff.jacobian(x -> relative_motion(LargeRotations(), g, x), dv(z, z, z, (-1e-3, 0, 0)))
    @test all(isfinite, J)
    @test J[4, 10] ≈ 1.0 atol = 1e-6
    # relative Cardan angles equal the plain difference away from the wrap
    R = cardan_matrix(SVector(0.3, -0.2, 0.5)); φ0 = SVector(0.1, 0.05, -0.2)
    @test cardan_angles(R, φ0) ≈ cardan_angles(R) - φ0 atol = 1e-14
end

@testset "SmallRotations is the linearization of LargeRotations also when orientation_b ≠ orientation" begin
    g = Geom(zeros(3), I, rotx(π / 2))
    d = dv(zeros(3), zeros(3), zeros(3), (0, 1e-4, 0))
    ql = relative_motion(LargeRotations(), g, d)
    qs = relative_motion(SmallRotations(), g, d)
    @test ql[4:6] ≈ [0, 0, -1e-4] atol = 1e-12
    @test qs ≈ ql atol = 1e-12
    for _ in 1:5
        g = Geom(randn(rng, 3), randE(rng), randE(rng))
        J = ForwardDiff.jacobian(x -> relative_motion(LargeRotations(), g, x), zeros(SVector{12}))
        @test J ≈ ConnectorElement._bmatrix(SmallRotations(), g) atol = 1e-12
        d = dv(1e-6 * randn(rng, 3), 1e-6 * randn(rng, 3), 1e-6 * randn(rng, 3), 1e-6 * randn(rng, 3))
        @test relative_motion(SmallRotations(), g, d) ≈ relative_motion(LargeRotations(), g, d) atol = 1e-11
    end
    # E0b = E0: rotations are E0'(θ_B − θ_A) as before
    E0 = randE(rng); g = Geom(randn(rng, 3), E0)
    B = ConnectorElement._bmatrix(SmallRotations(), g)
    @test B[4:6, 4:6] ≈ -E0' atol = 1e-12
    @test B[4:6, 10:12] ≈ E0' atol = 1e-12
end

@testset "behavior validation" begin
    h1 = TabularHardening([1.0, 2.0], [0.0, 1.0])
    @test_throws ArgumentError Plasticity(1, h1; scale = 0)
    @test_throws ArgumentError Plasticity(1, h1; scale = -1.0)
    @test_throws ArgumentError ConnectorBehavior(elastic = (-1.0, 1, 1, 0, 0, 0))
    @test_throws ArgumentError ConnectorBehavior(elastic = (1.0, 1, 1, 0, 0, -1e-9))
end

@testset "ReturnMappingError on a non-converging return mapping" begin
    # softening then hardening table: the Newton iteration of the return mapping cycles
    hc = TabularHardening([1.0, 0.9155768884500787, 11.435206849277684, 13.494000967388077],
                          [0.0, 0.0988076537808424, 0.35196303966902354, 0.4490084301008988])
    mk(m) = ConnectorBehavior(elastic = (1.0, 1.0, 1.0, 0, 0, 0), plastic = m)
    b1 = mk(Plasticity(1, hc))
    bs = mk(Plasticity(1, hc; scale = 2.0))
    bc = mk(CoupledPlasticity((1, 3), hc; scale = (1.0, 2.0)))
    @test_throws ReturnMappingError connector_response(b1, SVector(2.0, 0.0, 0.0, 0.0, 0.0, 0.0), initial_state(b1))
    @test_throws ReturnMappingError connector_response(bs, SVector(5.0, 0.0, 0.0, 0.0, 0.0, 0.0), initial_state(bs))
    @test_throws ReturnMappingError connector_response(bc, SVector(5.0, 0.0, 0.0, 0.0, 0.0, 0.0), initial_state(bc))
    @test occursin("did not converge", sprint(showerror, ReturnMappingError("did not converge")))
    # converging cases are unaffected
    h1 = TabularHardening([1.0, 2.0], [0.0, 1.0])
    bok = ConnectorBehavior(elastic = (10.0, 10.0, 10.0, 0, 0, 0), plastic = Plasticity(1, h1))
    Q, _, _ = connector_response(bok, SVector(0.5, 0.0, 0.0, 0.0, 0.0, 0.0), initial_state(bok))
    @test isfinite(Q[1]) && Q[1] > 1.0
end

@testset "Pinching4 construction does not need a convertible backbone" begin
    p = merge(EXAMPLE, (stress4p = 0.0, stress4n = 0.0))      # full capacity loss at point 4
    m = Pinching4(1, p)
    b = ConnectorBehavior(elastic = (m.k0, 0, 0, 0, 0, 0), plastic = m)
    st = initial_state(b)
    F = Float64[]
    for e in range(0.0, S_EX[4] * 1.2; length = 50)
        Q, _, st = connector_response(b, SVector(e, 0.0, 0.0, 0.0, 0.0, 0.0), st)
        push!(F, Q[1])
    end
    @test all(isfinite, F) && maximum(F) > 1000 && F[end] < 100
    @test_throws ArgumentError pinching4_hardening(p)
    # validation
    @test_throws ArgumentError Pinching4(1, merge(EXAMPLE, (strain2p = S_EX[3], strain3p = S_EX[2])))
    @test_throws ArgumentError Pinching4(1, merge(EXAMPLE, (strain1p = -S_EX[1],)))
    @test_throws ArgumentError Pinching4(1, merge(EXAMPLE, (strain2n = -S_EX[4], strain4n = -S_EX[2])))
    @test_throws ArgumentError Pinching4(1, merge(EXAMPLE, (stress1p = -F_EX[1],)))
    @test_throws ArgumentError Pinching4(1, merge(EXAMPLE, (stress1n = F_EX[1],)))
    @test_throws ArgumentError Pinching4(1, merge(EXAMPLE, (strain1n = S_EX[1],)))
end

@testset "Pinching4 plastic motion uses the stiffness of the loading side" begin
    p = merge(EXAMPLE, (strain1n = -2S_EX[1], strain2n = -2S_EX[2], strain3n = -2S_EX[3], strain4n = -2S_EX[4]))
    m = Pinching4(1, p)
    @test m.k0n ≈ m.k0 / 2
    st = initial_state(m)
    for e in (-1e-4, -2e-4, -3e-4, -4e-4)                   # elastic on the (softer) negative side
        _, _, st = response(m, SVector(m.k0), SVector(e), st)
    end
    up, pc = plastic_motion(m, st)
    @test abs(up[1]) < 1e-6 && pc < 1e-6
end

function _raw_set(b; kin = LargeRotations(), kw...)
    dofs = reshape(collect(1:12), 12, 1)
    return ConnectorSet("c", b, dofs, [(0.0, 0.0, 0.0)], [(1.0, 0.0, 0.0)]; kinematics = kin, kw...)
end
_asm!(set, u) = (K = sparse(ones(12, 12)); f = zeros(12); assemble_connectors!(K, f, set, u); (K, f))

@testset "restore_connectors! restores the output quantities" begin
    set = _raw_set(bpl)
    u1 = 0.1 * randn(MersenneTwister(1), 12)
    _asm!(set, u1); commit_connectors!(set)
    r1 = connector_results(set); ax1 = copy(set.axes)
    _asm!(set, 5 * randn(MersenneTwister(3), 12))                 # failed iterate
    @test connector_results(set).CU != r1.CU
    restore_connectors!(set)
    r2 = connector_results(set)
    @test r2.CU == r1.CU && r2.CUR == r1.CUR && r2.CTF == r1.CTF && r2.CTM == r1.CTM
    @test r2.CUP == r1.CUP && r2.CUPEQ == r1.CUPEQ && r2.F_global == r1.F_global
    @test set.axes == ax1
end

@testset "inactive component groups report zero CU / CUR" begin
    bt = ConnectorBehavior(elastic = (10.0, 10.0, 10.0, 0, 0, 0))
    br = ConnectorBehavior(elastic = (0, 0, 0, 10.0, 10.0, 10.0))
    u = dv((0.1, 0.0, 0.0), (0.3, -0.2, 0.1), (0.2, 0.1, 0.0), (0.5, 0.1, -0.3))
    st = _raw_set(bt); _asm!(st, u)
    rt = connector_results(st)
    @test all(==(0), rt.CUR) && any(!=(0), rt.CU) && any(!=(0), rt.CTF)
    sr = _raw_set(br); _asm!(sr, u)
    rr = connector_results(sr)
    @test all(==(0), rr.CU) && any(!=(0), rr.CUR)
end

@testset "constructor validation" begin
    b = ConnectorBehavior(elastic = (10.0, 10.0, 10.0, 0, 0, 0))
    dofs = reshape(collect(1:12), 12, 1)
    @test_throws ArgumentError ConnectorSet("c", b, dofs, [(0.0, 0.0, 0.0)], [(1.0, 0.0, 0.0)]; labels = [1, 2])
    @test _raw_set(b; labels = [7]).labels == [7]
    grid = Grid([Line((1, 2))], [Node((0.0, 0.0, 0.0)), Node((1.0, 0.0, 0.0))])
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefLine,1}()^3)
    add!(dh, :θ, Lagrange{RefLine,1}()^2)
    close!(dh)
    @test_throws ArgumentError NodeDofMap(dh)
    dh2 = DofHandler(grid)
    add!(dh2, :u, Lagrange{RefLine,2}()^3)
    add!(dh2, :θ, Lagrange{RefLine,1}()^3)
    close!(dh2)
    @test_throws ArgumentError NodeDofMap(dh2)
end
