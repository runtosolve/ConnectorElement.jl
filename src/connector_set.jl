# A set of connectors sharing behavior and kinematics, with Ferrite sparsity/assembly hooks.

"""
    NodeDofMap(dh; u = :u, θ = :θ)

Global dof numbers of the displacement and rotation components of every node (3 × nnodes
each, 0 where the node has no such dofs). The fields must have 3 components and one
interpolation node per cell node (otherwise an `ArgumentError` is thrown).
"""
struct NodeDofMap
    u::Matrix{Int}
    θ::Matrix{Int}
end

function NodeDofMap(dh::Ferrite.DofHandler; u::Symbol = :u, θ::Symbol = :θ)
    grid = dh.grid
    nn = getnnodes(grid)
    mu = zeros(Int, 3, nn); mθ = zeros(Int, 3, nn)
    for sdh in dh.subdofhandlers
        fields = Ferrite.getfieldnames(sdh)
        has_u = u in fields; has_θ = θ in fields
        for (has, nm) in ((has_u, u), (has_θ, θ))
            has || continue
            nd = length(dof_range(sdh, nm)); nnc = length(getcells(grid, first(sdh.cellset)).nodes)
            nd == 3 * nnc ||
                throw(ArgumentError("field :$nm must have 3 components and one interpolation node per cell node ($nd dofs per cell for $nnc cell nodes)"))
        end
        ru = has_u ? dof_range(sdh, u) : 1:0
        rθ = has_θ ? dof_range(sdh, θ) : 1:0
        for cid in sdh.cellset
            cd = celldofs(dh, cid)
            nodes = getcells(grid, cid).nodes
            for (i, nd) in enumerate(nodes), c in 1:3
                has_u && (mu[c, nd] = cd[ru[3(i - 1) + c]])
                has_θ && (mθ[c, nd] = cd[rθ[3(i - 1) + c]])
            end
        end
    end
    return NodeDofMap(mu, mθ)
end

"""
    ConnectorSet

State and data of n connectors: `dofs` (12 × n, 0 = absent/inactive), per-connector `geom`,
`committed`/`trial` behavior states, latest relative motion `q` and force `Q` (6 × n) and the
latest connector axes `axes` (R_A E0). `q_committed`, `Q_committed` and `axes_committed` hold the
values of the last `commit_connectors!` (restored by `restore_connectors!`).
"""
mutable struct ConnectorSet{B<:ConnectorBehavior,S,K<:AbstractKinematics}
    name::String
    behavior::B
    kinematics::K
    node_a::Vector{Int}
    node_b::Vector{Int}
    dofs::Matrix{Int}
    geom::Vector{Geom}
    committed::Vector{S}
    trial::Vector{S}
    q::Matrix{Float64}
    Q::Matrix{Float64}
    axes::Vector{SMatrix{3,3,Float64,9}}
    labels::Vector{Int}
    q_committed::Matrix{Float64}
    Q_committed::Matrix{Float64}
    axes_committed::Vector{SMatrix{3,3,Float64,9}}
end

_pts(X::AbstractMatrix) = (size(X, 1) == 3 || throw(ArgumentError("coordinate matrix must be 3 × n"));
                           [SVector{3,Float64}(X[1, i], X[2, i], X[3, i]) for i in 1:size(X, 2)])
_pts(X::AbstractVector) = [SVector{3,Float64}(x[1], x[2], x[3]) for x in X]

function _orientations(o, n)
    f(E) = begin
        M = SMatrix{3,3,Float64,9}(E)
        (norm(M' * M - I) < 1e-8 && det(M) > 0) ||
            throw(ArgumentError("connector orientation must be orthonormal and right-handed"))
        M
    end
    o isa UniformScaling && return fill(f(Matrix{Float64}(o, 3, 3)), n)
    o isa AbstractMatrix && return fill(f(o), n)
    length(o) == n || throw(ArgumentError("need one orientation per connector"))
    return [f(E) for E in o]
end

# Which groups of components are active: translational (1-3) and rotational (4-6).
function _active_groups(b::ConnectorBehavior)
    trans = any(!=(0), b.elastic[1:3]) || any(m -> any(<=(3), components(m)), b.models)
    rot = any(!=(0), b.elastic[4:6]) || any(m -> any(>=(4), components(m)), b.models)
    return trans, rot
end

function _build(name, b::ConnectorBehavior, kin::AbstractKinematics, dofs12::AbstractMatrix{<:Integer},
                Xa, Xb, orientation, orientation_b, labels, node_a, node_b)
    xa = _pts(Xa); xb = _pts(Xb)
    n = length(xa)
    length(labels) == n || throw(ArgumentError("labels must have one entry per connector ($n), got $(length(labels))"))
    (length(xb) == n && size(dofs12) == (12, n)) || throw(ArgumentError("inconsistent connector counts"))
    E0 = _orientations(orientation, n)
    E0b = orientation_b === nothing ? E0 : _orientations(orientation_b, n)
    trans, rot = _active_groups(b)
    (trans || rot) || throw(ArgumentError("connector has no active component"))
    dofs = Matrix{Int}(dofs12)
    geom = Geom[]
    for k in 1:n
        D = xb[k] - xa[k]
        push!(geom, Geom(D, E0[k], E0b[k]; cardan = !(kin isa FixedAxes)))
        da = view(dofs, :, k)
        trans && (any(==(0), da[[1:3; 7:9]]) && error("connector $k: translational component active but nodes lack :u dofs"))
        rot && (any(==(0), da[[4:6; 10:12]]) && error("connector $k: rotational component active but nodes lack θ dofs"))
        keepθA = rot || (trans && (kin isa LargeRotations || (kin isa SmallRotations && any(!=(0), D))))
        if trans && (kin isa LargeRotations || kin isa SmallRotations) && any(==(0), da[4:6]) && any(!=(0), D)
            @info "connector θ_A dofs absent: connector frame stays fixed" maxlog = 1
        end
        trans || (da[[1:3; 7:9]] .= 0)
        keepθA || (da[4:6] .= 0)
        rot || (da[10:12] .= 0)
    end
    S = typeof(initial_state(b))
    st0 = initial_state(b)
    return ConnectorSet{typeof(b),S,typeof(kin)}(String(name), b, kin, collect(Int, node_a), collect(Int, node_b), dofs, geom,
        fill(st0, n), fill(st0, n), zeros(6, n), zeros(6, n), copy(E0), collect(Int, labels),
        zeros(6, n), zeros(6, n), copy(E0))
end

_vec(x::Integer) = [Int(x)]
_vec(x) = collect(Int, x)

"""
    ConnectorSet(name, behavior, dh::Ferrite.DofHandler, node_a, node_b; kw...)
    ConnectorSet(name, behavior, node_a, node_b, map::NodeDofMap, x; kw...)
    ConnectorSet(name, behavior, dofs::AbstractMatrix{<:Integer}, Xa, Xb; kw...)

n connectors sharing one `behavior` and one kinematics type. `node_a`, `node_b` are node numbers
(an `Int` or a vector of n). The first method takes the node dofs and coordinates from the
DofHandler `dh` (fields `:u` and `:θ`), the second from a `NodeDofMap` and the node coordinates `x`
(a vector of 3-vectors or a 3 × nnodes matrix), the third from a raw 12 × n dof matrix (0 = absent
dof; rows = u_A, θ_A, u_B, θ_B) and the end coordinates `Xa`, `Xb` (the keywords `node_a` and
`node_b` are then only used for output).

Keywords:
- `orientation = I`: 3×3 matrix whose columns are the local axes 1, 2, 3 at node A (or one matrix per connector).
- `orientation_b = nothing`: the same at node B (default: equal to `orientation`).
- `kinematics = LargeRotations()`: `LargeRotations()`, `SmallRotations()` or `FixedAxes()`.
- `labels = 1:n`: connector labels for output; one entry per connector.
"""
function ConnectorSet(name, behavior::ConnectorBehavior, node_a, node_b, map::NodeDofMap, x;
                      orientation = I, orientation_b = nothing, kinematics::AbstractKinematics = LargeRotations(),
                      labels = nothing)
    na = _vec(node_a); nb = _vec(node_b); n = length(na)
    length(nb) == n || throw(ArgumentError("node_a and node_b must have equal length"))
    X = _pts(x)
    dofs = zeros(Int, 12, n)
    for k in 1:n
        dofs[1:3, k] = map.u[:, na[k]]; dofs[4:6, k] = map.θ[:, na[k]]
        dofs[7:9, k] = map.u[:, nb[k]]; dofs[10:12, k] = map.θ[:, nb[k]]
    end
    return _build(name, behavior, kinematics, dofs, X[na], X[nb], orientation, orientation_b,
                  labels === nothing ? (1:n) : labels, na, nb)
end

function ConnectorSet(name, behavior::ConnectorBehavior, dh::Ferrite.DofHandler, node_a, node_b; kw...)
    x = [n.x for n in dh.grid.nodes]
    return ConnectorSet(name, behavior, node_a, node_b, NodeDofMap(dh), x; kw...)
end

"Raw constructor from a 12 × n dof matrix (0 = absent) and end coordinates (non-Ferrite use)."
function ConnectorSet(name, behavior::ConnectorBehavior, dofs::AbstractMatrix{<:Integer}, Xa, Xb;
                      orientation = I, orientation_b = nothing, kinematics::AbstractKinematics = LargeRotations(),
                      labels = nothing, node_a = nothing, node_b = nothing)
    n = size(dofs, 2)
    return _build(name, behavior, kinematics, dofs, Xa, Xb, orientation, orientation_b,
                  labels === nothing ? (1:n) : labels,
                  node_a === nothing ? zeros(Int, n) : node_a, node_b === nothing ? zeros(Int, n) : node_b)
end

"Active global dofs of connector k (6 to 12 of them): the single source for sparsity and assembly."
connector_dofs(set::ConnectorSet, k::Integer) = [d for d in view(set.dofs, :, k) if d != 0]

"Add the connector couplings to a Ferrite sparsity pattern."
function add_connector_entries!(sp, set::ConnectorSet)
    for k in axes(set.dofs, 2)
        ds = connector_dofs(set, k)
        for i in ds, j in ds
            Ferrite.add_entry!(sp, i, j)
        end
    end
    return sp
end

@inline function _gather(u, dofs, k)
    return SVector{12,Float64}(ntuple(i -> (di = dofs[i, k]; di == 0 ? 0.0 : Float64(u[di])), 12))
end

"""
    element_response(set, k, u) -> (q, Q, fe, Ke)

Response of connector k at the global vector `u` from its committed state, without mutation
(12-dof quantities, zero at absent dofs).
"""
function element_response(set::ConnectorSet, k::Integer, u::AbstractVector)
    d = _gather(u, set.dofs, k)
    q, Q, fe, Ke, _ = element_force_tangent(set.kinematics, set.geom[k], set.behavior, d, set.committed[k])
    return q, Q, fe, Ke
end

"""
    assemble_connectors!(assembler, set, u)

Evaluate every connector from its committed state at `u`, store trial state, q, Q and the axes,
and assemble (Ke, fe). Call `commit_connectors!` right after the last assembly at an accepted `u`.
"""
function assemble_connectors!(assembler, set::ConnectorSet, u::AbstractVector)
    gd = Vector{Int}(undef, 12); idx = Vector{Int}(undef, 12)
    Kb = Matrix{Float64}(undef, 12, 12); fb = Vector{Float64}(undef, 12)
    for k in axes(set.dofs, 2)
        d = _gather(u, set.dofs, k)
        g = set.geom[k]
        q, Q, fe, Ke, st = element_force_tangent(set.kinematics, g, set.behavior, d, set.committed[k])
        set.trial[k] = st
        set.q[:, k] = q; set.Q[:, k] = Q
        set.axes[k] = current_axes(set.kinematics, g, d)
        m = 0
        for i in 1:12
            if set.dofs[i, k] != 0
                m += 1; idx[m] = i; gd[m] = set.dofs[i, k]
            end
        end
        for a in 1:m
            fb[a] = fe[idx[a]]
            for c in 1:m
                Kb[a, c] = Ke[idx[a], idx[c]]
            end
        end
        Ferrite.assemble!(assembler, view(gd, 1:m), view(Kb, 1:m, 1:m), view(fb, 1:m))
    end
    return assembler
end

function assemble_connectors!(K, f::AbstractVector, set::ConnectorSet, u::AbstractVector)
    assemble_connectors!(start_assemble(K, f; fillzero = false), set, u)
    return K, f
end

"""
    commit_connectors!(set)

Make the trial state (and the q, Q and axes used for output) of the last assembly the committed
one. Call it once, after the last assembly of a converged step.
"""
function commit_connectors!(set::ConnectorSet)
    copyto!(set.committed, set.trial)
    copyto!(set.q_committed, set.q); copyto!(set.Q_committed, set.Q)
    copyto!(set.axes_committed, set.axes)
    return set
end

"""
    restore_connectors!(set)

Reset the trial state, q, Q and axes to the last committed values. Call it after a cut-back
(a failed step), so that output does not mix the failed iterate with the committed state.
"""
function restore_connectors!(set::ConnectorSet)
    copyto!(set.trial, set.committed)
    copyto!(set.q, set.q_committed); copyto!(set.Q, set.Q_committed)
    copyto!(set.axes, set.axes_committed)
    return set
end
