# Connector kinematics: relative motion q = [q_t; φ] from the 12 element dofs
# d = [u_A; θ_A; u_B; θ_B] (global components), tangent by ForwardDiff for LargeRotations.

abstract type AbstractKinematics end

"""
Connector axes fixed in space: q_t = E0'(u_B - u_A), φ = E0'(θ_B - θ_A). Not moment-balanced if D ≠ 0.
The rotations are measured in the initial axes of node A; `orientation_b` is not used.
"""
struct FixedAxes <: AbstractKinematics end

"""
Small-rotation linearization of `LargeRotations` at d = 0 (constant 6×12 matrix B, the exact
Jacobian of the `LargeRotations` relative motion at d = 0). For `orientation_b = orientation`
the rotational rows are `E0'(θ_B − θ_A)`; otherwise they carry the factor T(φ0)⁻¹ that relates
rotation increments to Cardan angle increments at the reference angles φ0.
"""
struct SmallRotations <: AbstractKinematics end

"""
    LargeRotations(; geometric_stiffness = true)

Finite-rotation kinematics (translations plus Cardan angles): the connector axes follow node A.
`geometric_stiffness = false` drops the term G = ∂²(Q̄·q)/∂d² from the tangent.
"""
struct LargeRotations <: AbstractKinematics
    geometric_stiffness::Bool
end
LargeRotations(; geometric_stiffness::Bool = true) = LargeRotations(geometric_stiffness)

"""
Per-connector geometry: D = X_B - X_A, axes E0 at A, E0b at B, reference Cardan angles φ0, and
the constant 6×12 matrix `Bsmall` of `SmallRotations` (Jacobian of `LargeRotations` at d = 0).
"""
struct Geom
    D::SVector{3,Float64}
    E0::SMatrix{3,3,Float64,9}
    E0b::SMatrix{3,3,Float64,9}
    φ0::SVector{3,Float64}
    Bsmall::SMatrix{6,12,Float64,72}
end

function _large_motion(D, E0, E0b, φ0, d::SVector{12,T}) where {T}
    RA = expmap(SVector(d[4], d[5], d[6])); RB = expmap(SVector(d[10], d[11], d[12]))
    dd = D + SVector(d[7], d[8], d[9]) - SVector(d[1], d[2], d[3])
    qt = E0' * (RA' * dd - D)
    φ = cardan_angles(E0' * (RA' * RB) * E0b, φ0)
    return vcat(qt, φ)
end

function Geom(D::SVector{3,Float64}, E0::SMatrix{3,3,Float64,9}, E0b::SMatrix{3,3,Float64,9}, φ0::SVector{3,Float64})
    B = ForwardDiff.jacobian(x -> _large_motion(D, E0, E0b, φ0, x), zero(SVector{12,Float64}))
    return Geom(D, E0, E0b, φ0, SMatrix{6,12,Float64,72}(B))
end

function Geom(D, E0, E0b = E0; cardan::Bool = true)
    E0 = SMatrix{3,3,Float64,9}(E0); E0b = SMatrix{3,3,Float64,9}(E0b)
    φ0 = cardan ? cardan_angles(E0' * E0b) : zero(SVector{3,Float64})
    return Geom(SVector{3,Float64}(D), E0, E0b, φ0)
end

@inline _uA(d) = SVector(d[1], d[2], d[3])
@inline _θA(d) = SVector(d[4], d[5], d[6])
@inline _uB(d) = SVector(d[7], d[8], d[9])
@inline _θB(d) = SVector(d[10], d[11], d[12])

"Constant 6×12 matrix B with q = B d (FixedAxes, SmallRotations)."
_bmatrix(::SmallRotations, g::Geom) = g.Bsmall
function _bmatrix(::FixedAxes, g::Geom)
    I3 = one(SMatrix{3,3,Float64,9}); Z = zero(SMatrix{3,3,Float64,9})
    Et = g.E0'
    Bt = Et * hcat(-I3, Z, I3, Z)
    Br = Et * hcat(Z, -I3, Z, I3)
    return vcat(Bt, Br)
end

"""
    relative_motion(kin, geom, d::SVector{12}) -> q::SVector{6}
"""
relative_motion(kin::Union{FixedAxes,SmallRotations}, g::Geom, d::SVector{12}) = _bmatrix(kin, g) * d

function relative_motion(::LargeRotations, g::Geom, d::SVector{12,T}) where {T}
    return _large_motion(g.D, g.E0, g.E0b, g.φ0, d)
end

"Current connector axes at A (columns): R_A E0 for LargeRotations, E0 otherwise."
current_axes(::LargeRotations, g::Geom, d) = expmap(_θA(d)) * g.E0
current_axes(::AbstractKinematics, g::Geom, d) = g.E0

"""
    element_force_tangent(kin, geom, b, d, st) -> (q, Q, fe, Ke, st_trial)

12-dof internal force fe = JᵀQ and tangent Ke = JᵀCJ + G (G only for LargeRotations with
`geometric_stiffness`). The behavior is always called with plain Float64 q.
"""
function element_force_tangent(kin::Union{FixedAxes,SmallRotations}, g::Geom, b::ConnectorBehavior,
                               d::SVector{12,Float64}, st)
    B = _bmatrix(kin, g)
    q = B * d
    Q, C, st2 = connector_response(b, q, st)
    return q, Q, B' * Q, B' * C * B, st2
end

function element_force_tangent(kin::LargeRotations, g::Geom, b::ConnectorBehavior, d::SVector{12,Float64}, st)
    qfun = x -> relative_motion(kin, g, x)
    q = qfun(d)
    Q, C, st2 = connector_response(b, q, st)
    J = ForwardDiff.jacobian(qfun, d)
    fe = J' * Q
    Ke = J' * C * J
    if kin.geometric_stiffness
        Ke += ForwardDiff.hessian(x -> dot(Q, qfun(x)), d)
    end
    return q, Q, fe, Ke, st2
end
