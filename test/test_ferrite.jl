function make_model(kin, b; nodeA_fixed = true)
    grid = Grid([Line((1, 2))], [Node((0.0, 0.0, 0.0)), Node((10.0, 0.0, 0.0))])
    addnodeset!(grid, "A", Set([1])); addnodeset!(grid, "B", Set([2]))
    dh = DofHandler(grid)
    add!(dh, :u, Lagrange{RefLine,1}()^3)
    add!(dh, :θ, Lagrange{RefLine,1}()^3)
    close!(dh)
    set = ConnectorSet("c", b, dh, [1], [2]; kinematics = kin)
    sp = init_sparsity_pattern(dh)
    add_connector_entries!(sp, set)
    K = allocate_matrix(sp)
    return grid, dh, set, K
end

# prescribed dofs: dict (node, :u/:θ, comp) => final value; load factor t scales it
function make_ch(dh, presc)
    ch = ConstraintHandler(dh)
    for ((nodeset, fld, comp), v) in presc
        add!(ch, Dirichlet(fld, getnodeset(dh.grid, nodeset), (x, t) -> t * v, [comp]))
    end
    close!(ch)
    return ch
end

function newton!(u, K, f, set, ch, t; fext = zeros(length(u)), tol = 1e-11, maxit = 30)
    update!(ch, t); apply!(u, ch)
    hist = Float64[]
    for _ in 1:maxit
        fill!(K.nzval, 0.0); fill!(f, 0.0)
        assemble_connectors!(K, f, set, u)
        r = f - fext
        apply_zero!(K, r, ch)
        push!(hist, norm(r))
        hist[end] < tol && return hist
        u .-= K \ r
    end
    error("Newton did not converge: $hist")
end

@testset "linear (SmallRotations, FixedAxes)" begin
    kk = (1000.0, 2000.0, 3000.0, 400.0, 500.0, 600.0)
    b = ConnectorBehavior(elastic = kk)
    for kin in (SmallRotations(), FixedAxes())
        grid, dh, set, K = make_model(kin, b)
        @test sparse(K) isa SparseMatrixCSC
        presc = Dict(("A", :u, c) => 0.0 for c in 1:3); merge!(presc, Dict(("A", :θ, c) => 0.0 for c in 1:3))
        ch = make_ch(dh, presc)
        u = zeros(ndofs(dh)); f = zeros(ndofs(dh))
        dm = NodeDofMap(dh)
        fext = zeros(ndofs(dh)); F = (1.0, 2.0, 3.0); M = (4.0, 5.0, 6.0)
        for c in 1:3
            fext[dm.u[c, 2]] = F[c]; fext[dm.θ[c, 2]] = M[c]
        end
        hist = newton!(u, K, f, set, ch, 1.0; fext)
        @test length(hist) <= 3
        @test [u[dm.u[c, 2]] for c in 1:3] ≈ collect(F) ./ collect(kk[1:3])
        @test [u[dm.θ[c, 2]] for c in 1:3] ≈ collect(M) ./ collect(kk[4:6])
        res = connector_results(set)
        @test vec(res.CTF) ≈ collect(F) && vec(res.CTM) ≈ collect(M)
    end
end

@testset "finite rotation: prescribed θ_B" begin
    kk = (1000.0, 2000.0, 3000.0, 400.0, 500.0, 600.0)
    b = ConnectorBehavior(elastic = kk)
    grid, dh, set, K = make_model(LargeRotations(), b)
    presc = Dict{Tuple{String,Symbol,Int},Float64}()
    for c in 1:3
        presc[("A", :u, c)] = 0.0; presc[("A", :θ, c)] = 0.0
    end
    presc[("B", :θ, 1)] = 0.0; presc[("B", :θ, 2)] = 0.0; presc[("B", :θ, 3)] = 1.0
    ch = make_ch(dh, presc)
    u = zeros(ndofs(dh)); f = zeros(ndofs(dh))
    hist = newton!(u, K, f, set, ch, 1.0)
    res = connector_results(set)
    @test set.Q[6, 1] ≈ kk[6] atol = 1e-9
    @test set.q[:, 1] ≈ [0, 0, 0, 0, 0, 1.0] atol = 1e-9
    @test norm(res.CTF) < 1e-9
end

@testset "finite rotation: pivot arm and quadratic convergence" begin
    kk = (1000.0, 2000.0, 3000.0, 400.0, 500.0, 600.0)
    b = ConnectorBehavior(elastic = kk)
    ψ = 1.0
    # A rotates by ψ about z with both u fixed; θ_B free -> rotates rigidly with A, u_B fixed: pure pivot arm
    grid, dh, set, K = make_model(LargeRotations(), b)
    presc = Dict{Tuple{String,Symbol,Int},Float64}()
    for c in 1:3
        presc[("A", :u, c)] = 0.0; presc[("B", :u, c)] = 0.0
        presc[("A", :θ, c)] = c == 3 ? ψ : 0.0
    end
    ch = make_ch(dh, presc)
    u = zeros(ndofs(dh)); f = zeros(ndofs(dh))
    hist = newton!(u, K, f, set, ch, 1.0)
    dm = NodeDofMap(dh)
    @test [u[dm.θ[c, 2]] for c in 1:3] ≈ [0, 0, ψ] atol = 1e-9           # θ_B follows A
    q_hand = 10 .* [cos(ψ) - 1, -sin(ψ), 0.0]
    @test set.q[1:3, 1] ≈ q_hand atol = 1e-9
    Qt = [kk[1] * q_hand[1], kk[2] * q_hand[2], 0.0]
    R = [cos(ψ) -sin(ψ) 0; sin(ψ) cos(ψ) 0; 0 0 1]
    fB = R * Qt
    fill!(K.nzval, 0.0); fill!(f, 0.0); assemble_connectors!(K, f, set, u)        # reaction forces
    @test [f[dm.u[c, 2]] for c in 1:3] ≈ fB atol = 1e-8
    @test [f[dm.u[c, 1]] for c in 1:3] ≈ -fB atol = 1e-8
    # genuinely nonlinear: A rotates about a general axis, θ_B free -> Newton must find θ_B = θ_A
    ψv = (0.6, -0.5, 0.7)
    grid, dh, set, K = make_model(LargeRotations(), b)
    presc = Dict{Tuple{String,Symbol,Int},Float64}()
    for c in 1:3
        presc[("A", :u, c)] = 0.0; presc[("B", :u, c)] = 0.0; presc[("A", :θ, c)] = ψv[c]
    end
    ch = make_ch(dh, presc)
    u = zeros(ndofs(dh)); f = zeros(ndofs(dh))
    hist = newton!(u, K, f, set, ch, 1.0)
    dm = NodeDofMap(dh)
    println("general-axis pivot Newton residual history: ", hist)
    @test [u[dm.θ[c, 2]] for c in 1:3] ≈ collect(ψv) atol = 1e-8
    @test length(hist) >= 4
    for i in 1:length(hist)-1          # quadratic once close: r_{k+1} ≲ 0.01 r_k²
        (hist[i] < 10 && hist[i+1] > 1e-12) && @test hist[i+1] < 0.01 * hist[i]^2
    end
end

@testset "nonlinear u_B solve" begin
    kk = (1000.0, 2000.0, 3000.0, 400.0, 500.0, 600.0)
    b = ConnectorBehavior(elastic = kk)
    ψ = 1.0
    # quadratic convergence on a nonlinear problem: free u_B, prescribed θ_A and θ_B
    grid, dh, set, K = make_model(LargeRotations(), b)
    presc = Dict{Tuple{String,Symbol,Int},Float64}()
    for c in 1:3
        presc[("A", :u, c)] = 0.0
        presc[("A", :θ, c)] = c == 3 ? ψ : 0.0
        presc[("B", :θ, c)] = c == 3 ? ψ : 0.0
    end
    ch = make_ch(dh, presc)
    u = zeros(ndofs(dh)); f = zeros(ndofs(dh))
    hist = newton!(u, K, f, set, ch, 1.0)
    dm = NodeDofMap(dh)
    @test [u[dm.u[c, 2]] for c in 1:3] ≈ 10 .* [cos(ψ) - 1, sin(ψ), 0.0] atol = 1e-8   # rigid rotation about A, u_B = (R-I)D
    @test norm(set.Q[:, 1]) < 1e-8
end

@testset "plastic cyclic steps with cut-back" begin
    h = TabularHardening(FAST_F, FAST_P)
    b = ConnectorBehavior(elastic = (FAST_K1, FAST_K2, FAST_K1, 4e5, 4e5, 4e5), plastic = CoupledPlasticity((1, 3), h))
    amp = [0.01, 0.03, -0.02, 0.06, -0.08, 0.1, 0.02, -0.15, 0.2]
    function run(cutback)
        grid, dh, set, K = make_model(LargeRotations(), b)
        presc = Dict{Tuple{String,Symbol,Int},Float64}()
        for c in 1:3
            presc[("A", :u, c)] = 0.0; presc[("A", :θ, c)] = 0.0
        end
        presc[("B", :u, 1)] = 1.0; presc[("B", :u, 3)] = 0.5
        ch = make_ch(dh, presc)
        u = zeros(ndofs(dh)); f = zeros(ndofs(dh))
        out = Float64[]
        for a in amp
            if cutback           # failed attempt at a wildly different load factor, then restore
                u0 = copy(u)
                newton!(u, K, f, set, ch, 3a)
                restore_connectors!(set); u .= u0
            end
            newton!(u, K, f, set, ch, a)
            commit_connectors!(set)
            append!(out, set.Q[:, 1]); push!(out, set.committed[1][1].p)
        end
        return out
    end
    o1 = run(false); o2 = run(true)
    @test o1 == o2
    @test maximum(o1) > 0 && last(o1) > FAST_P[2]
end

@testset "dof maps and constructors" begin
    b = ConnectorBehavior(elastic = (1.0, 1, 1, 0, 0, 0))
    grid, dh, set, K = make_model(FixedAxes(), b)
    @test length(connector_dofs(set, 1)) == 6              # no rotational components: only u dofs
    b2 = ConnectorBehavior(elastic = (1.0, 1, 1, 1, 1, 1))
    _, _, set2, _ = make_model(LargeRotations(), b2)
    @test length(connector_dofs(set2, 1)) == 12
    rows = connector_rows(set2; time = 0.5)
    @test rows[1].time == 0.5 && haskey(rows[1], :CTM3) && haskey(rows[1], :CU1)
    @test_throws ArgumentError ConnectorSet("x", b, reshape(1:12, 12, 1), [(0.0, 0, 0)], [(1.0, 0, 0)]; orientation = [1.0 0 0; 0 1 0; 0 0 -1])
    # rotational component but no θ dofs
    @test_throws ErrorException ConnectorSet("x", b2, vcat(reshape(1:3, 3, 1), zeros(Int, 3, 1), reshape(4:6, 3, 1), zeros(Int, 3, 1)), [(0.0, 0, 0)], [(1.0, 0, 0)])
end
