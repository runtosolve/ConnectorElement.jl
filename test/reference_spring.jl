# Independent reference implementation (names prefixed Ref) of a fixed-axes translational spring with coupled
# 1-3 radial-return plasticity, used to cross-check the package. Requires StaticArrays and LinearAlgebra.

struct RefConnectorBehavior
    name::String
    k1::Float64
    k2::Float64
    k3::Float64
    hard_F::Vector{Float64}     # yield force vs plastic motion (Abaqus *Connector Hardening, tabular)
    hard_p::Vector{Float64}
end

"yield force and slope at the plastic motion p (constant beyond the last point)"
function Ref_yield_force(b::RefConnectorBehavior, p)
    F = b.hard_F; pp = b.hard_p
    n = length(F)
    (n == 1 || p >= pp[end]) && return F[end], 0.0
    i = max(searchsortedlast(pp, p), 1)
    H = (F[i+1] - F[i]) / (pp[i+1] - pp[i])
    return F[i] + H * (p - pp[i]), H
end

mutable struct RefSpringState
    δp::SVector{2,Float64}     # plastic relative motion (components 1, 3)
    p::Float64                 # accumulated plastic motion
end
RefSpringState() = RefSpringState(zero(SVector{2,Float64}), 0.0)
"""
    Ref_spring_response(b, δ, st) -> (F::SVector{3}, K::SMatrix{3,3}, new_state)

Connector force and consistent tangent for the relative displacement δ (global X, Y, Z).
"""
function Ref_spring_response(b::RefConnectorBehavior, δ::SVector{3,Float64}, st::RefSpringState)
    k0 = b.k1
    e = SVector(δ[1], δ[3]) - st.δp
    Ftr = k0 * e
    nF = norm(Ftr)
    Fy, H = Ref_yield_force(b, st.p)
    F2 = b.k2 * δ[2]
    if nF <= Fy * (1 + 1e-12) || nF == 0.0
        F = SVector(Ftr[1], F2, Ftr[2])
        K = SMatrix{3,3,Float64,9}(k0, 0, 0, 0, b.k2, 0, 0, 0, b.k3)
        return F, K, st
    end
    # radial return with piecewise-linear hardening: nF − k0 Δγ = Fy(p + Δγ)
    Δγ = 0.0; p = st.p
    for _ in 1:50
        Fy, H = Ref_yield_force(b, p + Δγ)
        r = nF - k0 * Δγ - Fy
        abs(r) <= 1e-10 * max(Fy, 1.0) && break
        Δγ += r / (k0 + H)
        Δγ = max(Δγ, 0.0)
    end
    nvec = Ftr / nF
    F13 = Ftr - k0 * Δγ * nvec
    F = SVector(F13[1], F2, F13[2])
    # consistent tangent in the (1,3) plane: k0 (1 − k0Δγ/nF)(I − n nᵀ) + k0 H/(k0+H) n nᵀ
    a = k0 * (1 - k0 * Δγ / nF); c = k0 * H / (k0 + H)
    K11 = a * (1 - nvec[1]^2) + c * nvec[1]^2
    K33 = a * (1 - nvec[2]^2) + c * nvec[2]^2
    K13 = (c - a) * nvec[1] * nvec[2]
    K = SMatrix{3,3,Float64,9}(K11, 0, K13, 0, b.k2, 0, K13, 0, K33)
    return F, K, RefSpringState(st.δp + Δγ * nvec, st.p + Δγ)
end
