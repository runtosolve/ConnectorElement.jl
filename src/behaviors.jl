# Connector behavior: elastic stiffness per component plus optional plasticity groups.
#
# Component-model interface (`Plasticity`, `CoupledPlasticity` and `Pinching4` implement it):
#   components(m)::NTuple{N,Int}      components of the 6-vector q it acts on
#   initial_state(m)                  isbits committed state
#   response(m, k::SVector{N}, q::SVector{N}, st) -> (Q::SVector{N}, C::SMatrix{N,N}, st_trial)
#                                     pure function of the committed state and the TOTAL q
#   plastic_motion(m, st) -> (up::SVector{N}, p)   for output (CUP, CUPEQ)
# A model needs no hardening table: `hardening(m)` returns `nothing` unless the model has an `h` field.

abstract type AbstractComponentModel end

"""
    ReturnMappingError(msg)

Thrown by the plasticity return mapping when it does not converge (or its derivative vanishes).
A nonlinear solver can catch it and cut the step back.
"""
struct ReturnMappingError <: Exception
    msg::String
end
Base.showerror(io::IO, e::ReturnMappingError) = print(io, "ReturnMappingError: ", e.msg)

"Plastic state of a group of N components: plastic relative motion `up` and accumulated plastic motion `p`."
struct PlasticState{N}
    up::SVector{N,Float64}
    p::Float64
end

"""
    CoupledPlasticity(comps, h; scale = ntuple(_ -> 1.0, N))

Plasticity on the potential P = sqrt(Σ (F_i / R_i)²) (R = `scale`) over the components `comps`,
with tabular isotropic hardening `h` (yield force Fy(p) vs accumulated plastic motion p).
"""
struct CoupledPlasticity{N} <: AbstractComponentModel
    comps::NTuple{N,Int}
    h::TabularHardening
    scale::SVector{N,Float64}
end
function CoupledPlasticity(comps::NTuple{N,Int}, h::TabularHardening; scale = ntuple(_ -> 1.0, N)) where {N}
    all(>(0), scale) || throw(ArgumentError("scale factors must be positive"))
    return CoupledPlasticity{N}(comps, h, SVector{N,Float64}(scale))
end

"`Plasticity(c, h; scale = 1.0)`: plasticity of the single component `c`."
struct Plasticity <: AbstractComponentModel
    c::Int
    h::TabularHardening
    scale::Float64
end
function Plasticity(c::Integer, h::TabularHardening; scale = 1.0)
    scale > 0 || throw(ArgumentError("scale factor must be positive"))
    return Plasticity(Int(c), h, Float64(scale))
end

components(m::CoupledPlasticity) = m.comps
components(m::Plasticity) = (m.c,)
initial_state(::CoupledPlasticity{N}) where {N} = PlasticState{N}(zero(SVector{N,Float64}), 0.0)
initial_state(::Plasticity) = PlasticState{1}(zero(SVector{1,Float64}), 0.0)
hardening(m::Union{Plasticity,CoupledPlasticity}) = m.h
hardening(::AbstractComponentModel) = nothing
response(m::CoupledPlasticity, k, q, st) = plastic_group_response(m.h, m.scale, k, q, st)
response(m::Plasticity, k, q, st) = plastic_group_response(m.h, SVector(m.scale), k, q, st)
plastic_motion(::AbstractComponentModel, st::PlasticState) = (st.up, st.p)

"""
    plastic_group_response(h, R, k, q, st) -> (F, C, st_trial)

Radial return for a group of N components (one algorithm for 1-D and coupled groups):
trial F_i = k_i (q_i - up_i); yield when P = sqrt(Σ (F_i/R_i)²) > Fy(p). Plastic corrector
F_i = Ftr_i / s_i with s_i = 1 + a_i Δγ / Fy(p+Δγ), a_i = k_i/R_i², Newton on P(Δγ) = Fy(p+Δγ).
Isotropic groups (equal a_i, R_i = 1) use the closed-form expressions of the translational
spring (identical arithmetic).
"""
function plastic_group_response(h::TabularHardening, R::SVector{N,Float64}, k::SVector{N,Float64},
                                q::SVector{N,Float64}, st::PlasticState{N}) where {N}
    isotropic = all(==(1.0), R) && all(==(k[1]), k)
    e = q - st.up
    Ftr = k .* e
    Fy, H = yield_force(h, st.p)
    nF = isotropic ? norm(Ftr) : sqrt(sum(abs2, Ftr ./ R))
    if nF <= Fy * (1 + 1e-12) || nF == 0.0
        return Ftr, SMatrix{N,N,Float64}(Diagonal(k)), st
    end
    if isotropic
        k0 = k[1]
        Δγ = 0.0; p = st.p
        converged = false
        for _ in 1:51
            Fy, H = yield_force(h, p + Δγ)
            r = nF - k0 * Δγ - Fy
            if abs(r) <= 1e-10 * max(Fy, 1.0)
                converged = true
                break
            end
            Δγ += r / (k0 + H)
            Δγ = max(Δγ, 0.0)
        end
        converged || throw(ReturnMappingError("radial return did not converge in 50 iterations"))
        nvec = Ftr / nF
        F = Ftr - k0 * Δγ * nvec
        a = k0 * (1 - k0 * Δγ / nF); c = k0 * H / (k0 + H)
        nn = nvec * nvec'
        C = a * (one(SMatrix{N,N,Float64}) - nn) + c * nn
        return F, C, PlasticState{N}(st.up + Δγ * nvec, st.p + Δγ)
    end
    # anisotropic / scaled group
    a = k ./ (R .* R)
    Δγ = 0.0; p = st.p
    converged = false
    for _ in 1:51
        Fy, H = yield_force(h, p + Δγ)
        s = 1 .+ a .* (Δγ / Fy)
        F = Ftr ./ s
        P = sqrt(sum(abs2, F ./ R))
        g = P - Fy
        if abs(g) <= 1e-10 * max(Fy, 1.0)
            converged = true
            break
        end
        dsdγ = a .* ((Fy - Δγ * H) / Fy^2)
        dF = -F .* dsdγ ./ s
        dg = sum((F ./ (R .* R)) .* dF) / P - H
        dg == 0 && throw(ReturnMappingError("radial return: zero derivative of the yield condition"))
        Δγ = max(Δγ - g / dg, 0.0)
    end
    converged || throw(ReturnMappingError("radial return did not converge in 50 iterations (scaled or coupled group)"))
    Fy, H = yield_force(h, p + Δγ)
    s = 1 .+ a .* (Δγ / Fy)
    F = Ftr ./ s
    n = F ./ (R .* R .* Fy)
    dsdγ = a .* ((Fy - Δγ * H) / Fy^2)
    dF = -F .* dsdγ ./ s
    hh = H - sum(n .* dF)
    C = SMatrix{N,N,Float64}(ntuple(idx -> begin
            j = (idx - 1) ÷ N + 1; i = (idx - 1) % N + 1
            k[j] * ((i == j ? 1 / s[i] : 0.0) + dF[i] * n[j] / (s[j] * hh))
        end, N * N))
    return F, C, PlasticState{N}(st.up + Δγ * n, st.p + Δγ)
end

"""
    ConnectorBehavior(; name = "", elastic = (K1,...,K6), plastic = ())

Six elastic stiffnesses (K = 0 and no model: free component; K < 0 is rejected) and plastic
component models (`Plasticity`, `CoupledPlasticity`, `Pinching4`) acting on disjoint components.
State = tuple of model states.
"""
struct ConnectorBehavior{M<:Tuple}
    name::String
    elastic::SVector{6,Float64}
    models::M
end

function ConnectorBehavior(; name = "", elastic = (0, 0, 0, 0, 0, 0), plastic = ())
    k = SVector{6,Float64}(elastic...)
    all(>=(0), k) || throw(ArgumentError("elastic stiffnesses must not be negative"))
    models = plastic isa AbstractComponentModel ? (plastic,) : Tuple(plastic)
    used = Int[]
    for m in models
        for c in components(m)
            1 <= c <= 6 || throw(ArgumentError("component $c out of range 1:6"))
            c in used && throw(ArgumentError("component $c belongs to more than one plasticity model"))
            push!(used, c)
            k[c] > 0 || throw(ArgumentError("plastic component $c needs a positive elastic stiffness"))
        end
        h = hardening(m)
        if h !== nothing
            kmin = minimum(k[c] for c in components(m))
            kmin + min_slope(h) > 0 ||
                throw(ArgumentError("elastic stiffness plus the most negative hardening slope must be positive (components $(components(m)))"))
        end
    end
    return ConnectorBehavior{typeof(models)}(String(name), k, models)
end

initial_state(b::ConnectorBehavior) = map(initial_state, b.models)

"""
    connector_response(b, q::SVector{6}, st) -> (Q::SVector{6}, C::SMatrix{6,6}, st_trial)
"""
function connector_response(b::ConnectorBehavior, q::SVector{6,Float64}, st::Tuple)
    Q = MVector{6,Float64}(b.elastic .* q)
    C = zeros(MMatrix{6,6,Float64})
    for i in 1:6
        C[i, i] = b.elastic[i]
    end
    st_new = _apply_models(b.models, st, b.elastic, q, Q, C)
    return SVector(Q), SMatrix(C), st_new
end

_apply_models(::Tuple{}, ::Tuple{}, k, q, Q, C) = ()
function _apply_models(models::Tuple, st::Tuple, k, q, Q, C)
    m = first(models)
    comps = components(m)
    kk = SVector(map(i -> k[i], comps)); qq = SVector(map(i -> q[i], comps))
    Qm, Cm, stm = response(m, kk, qq, first(st))
    for (a, i) in enumerate(comps)
        Q[i] = Qm[a]
        for (b, j) in enumerate(comps)
            C[i, j] = Cm[a, b]
        end
    end
    return (stm, _apply_models(Base.tail(models), Base.tail(st), k, q, Q, C)...)
end
