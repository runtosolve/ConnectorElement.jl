using TOML

const P4DATA = joinpath(@__DIR__, "data")

# Example symmetric fastener backbone (lbf, in), no pinching or damage
const K0_EX = 1.5690769541506765e6
const F_EX  = [693.6160714285714, 1734.0410714285715, 1387.2330357142857, 564.0330357142857]
const UP_EX = [0.0, 0.08474629407382378, 0.14655124943096665, 0.5978532105197041]
const S_EX  = UP_EX .+ F_EX ./ K0_EX
const ZERO_CYC = (rDispP = 0.0, rForceP = 0.0, uForceP = 0.0, rDispN = 0.0, rForceN = 0.0, uForceN = 0.0,
                  gammaK1 = 0.0, gammaK2 = 0.0, gammaK3 = 0.0, gammaK4 = 0.0, gammaKLimit = 0.0,
                  gammaD1 = 0.0, gammaD2 = 0.0, gammaD3 = 0.0, gammaD4 = 0.0, gammaDLimit = 0.0,
                  gammaF1 = 0.0, gammaF2 = 0.0, gammaF3 = 0.0, gammaF4 = 0.0, gammaFLimit = 0.0, gE = 0.0)
const EXAMPLE = merge((dmgtype = "energy",
                     strain1p = S_EX[1], strain2p = S_EX[2], strain3p = S_EX[3], strain4p = S_EX[4],
                     strain1n = -S_EX[1], strain2n = -S_EX[2], strain3n = -S_EX[3], strain4n = -S_EX[4],
                     stress1p = F_EX[1], stress2p = F_EX[2], stress3p = F_EX[3], stress4p = F_EX[4],
                     stress1n = -F_EX[1], stress2n = -F_EX[2], stress3n = -F_EX[3], stress4n = -F_EX[4]),
                    ZERO_CYC)

function damage_params()
    t = TOML.parsefile(joinpath(P4DATA, "pinching4_damage_params.toml"))
    d = merge(t["fields"], t["damage_overrides"])
    ks = [Symbol(k) for k in keys(d) if k != "d"]
    return NamedTuple{Tuple(ks)}(Tuple(d[String(k)] for k in ks))
end

function read_csv(name)
    L = readlines(joinpath(P4DATA, name))[2:end]
    A = [parse.(Float64, split(l, ",")) for l in L]
    return first.(A), last.(A)
end

function drive(m, strains)
    st = initial_state(m); F = Float64[]
    for e in strains
        f, _, st = response(m, SVector(K0_OF[m]), SVector(e), st)
        push!(F, f[1])
    end
    return F, st
end
const K0_OF = IdDict{Any,Float64}()

@testset "pinching4_hardening reproduces the reference conversion" begin
    k0, h = pinching4_hardening(EXAMPLE)
    @test k0 ≈ 1.5690769541506765e6 rtol = 1e-15
    @test isapprox(h.F, [693.616, 1734.041, 1387.233, 564.033]; atol = 5e-4)
    @test isapprox(h.p, [0, 0.084746, 0.146551, 0.597853]; atol = 5e-7)
    @test h.p[1] == 0.0
    bad = merge(EXAMPLE, (stress1n = -1.0,))
    @test_throws ArgumentError pinching4_hardening(bad)
end

@testset "1-D Pinching4 vs OpenSees-logic reference CSVs" begin
    for (name, p) in (("example", EXAMPLE), ("damage", damage_params())), hist in ("monotonic", "cyclic")
        e, Fref = read_csv("pinching4_$(name)_$(hist).csv")
        m = Pinching4(1, p)
        K0_OF[m] = m.k0
        F, _ = drive(m, e)
        err = maximum(abs.(F .- Fref)) / maximum(abs.(Fref))
        println("  Pinching4 $name $hist: max rel. error = ", err)
        @test err <= 1e-9
    end
end

@testset "purity and cut-back" begin
    p = damage_params()
    m = Pinching4(1, p); k = SVector(m.k0)
    st = initial_state(m)
    for e in (0.01, 0.03, 0.06, 0.02, -0.04, -0.1, -0.05, 0.05)       # drive into branches 3/4
        _, _, st = response(m, k, SVector(e), st)
    end
    @test st.state in 1:4
    a = response(m, k, SVector(0.12), st)
    junk = response(m, k, SVector(-0.2), st)                          # a rejected trial must not leak
    b = response(m, k, SVector(0.12), st)
    @test a == b
    @test response(m, k, SVector(st.strain), st)[1] == SVector(st.stress)
    @test isbitstype(Pinching4State)
    # mismatching elastic stiffness
    @test_throws ArgumentError response(m, SVector(2m.k0), SVector(0.01), st)
end

@testset "monotonic Pinching4 equals Plasticity(1, h_equiv)" begin
    k0, h = pinching4_hardening(EXAMPLE)
    m = Pinching4(1, EXAMPLE); pl = Plasticity(1, h); k = SVector(k0)
    s4 = S_EX[4]
    st1 = initial_state(m); st2 = initial_state(pl)
    maxerr = 0.0; maxK = 0.0
    for e in range(0, s4, length = 400)
        F1, C1, st1 = response(m, k, SVector(e), st1)
        F2, C2, st2 = response(pl, k, SVector(e), st2)
        maxerr = max(maxerr, abs(F1[1] - F2[1]) / 1734.0)
    end
    @test maxerr <= 1e-9
    up, pc = ConnectorElement.plastic_motion(m, st1)
    @test up[1] ≈ UP_EX[4] atol = 1e-9
    @test pc ≈ UP_EX[4] atol = 1e-9                                 # monotonic: cumulative = plastic motion
end

@testset "ConnectorBehavior validation and Ferrite two-node model" begin
    k0 = K0_EX
    m1 = Pinching4(1, EXAMPLE); m3 = Pinching4(3, EXAMPLE)
    b = ConnectorBehavior(elastic = (k0, 2.9e7, k0, 5e3, 2e3, 5e3), plastic = (m1, m3))
    @test_throws ArgumentError ConnectorBehavior(elastic = (2k0, 2.9e7, k0, 5e3, 2e3, 5e3), plastic = (m1, m3)) |> bb ->
        connector_response(bb, SVector(0.01, 0, 0, 0, 0, 0.0), initial_state(bb))
    grid, dh, set, K = make_model(LargeRotations(), b)
    presc = Dict{Tuple{String,Symbol,Int},Float64}()
    for c in 1:3
        presc[("A", :u, c)] = 0.0; presc[("A", :θ, c)] = 0.0
    end
    presc[("B", :u, 1)] = 1.0; presc[("B", :u, 3)] = 0.5
    for c in 1:3
        presc[("B", :θ, c)] = 0.0
    end
    ch = make_ch(dh, presc)
    u = zeros(ndofs(dh)); f = zeros(ndofs(dh))
    Qmax = 0.0
    for a in (0.01, 0.03, -0.02, 0.06, -0.08, 0.1, 0.02, -0.15, 0.2)  # F in lbf: x-z in-plane, slips up to ~0.2 in.
        newton!(u, K, f, set, ch, a)
        commit_connectors!(set)
        Qmax = max(Qmax, abs(set.Q[1, 1]))
    end
    @test Qmax > 1000
    res = connector_results(set)
    @test res.CUP[1, 1] != 0 && res.CUPEQ[1, 1] > 0 && res.CUPEQ[2, 1] > 0
    @test isapprox(res.CU[1, 1], 0.2; atol = 1e-8)
end
