# Abaqus-style connector output.

"""
    connector_results(set) -> NamedTuple

Latest assembled results for n connectors: `labels`, `node_a`, `node_b`, CU (relative
displacements 3×n), CUR (relative rotations 3×n), CTF (forces 3×n), CTM (moments 3×n),
CUP (plastic relative motion 6×n), CUPEQ (accumulated plastic motion per model, nmodels×n) and
`F_global = R_A E0 Q_t`: the connector force `Q_t` expressed in global axes. This is the
element's internal force vector at node B (the `u_B` entries of `fe = JᵀQ`, to be balanced by the
external load at B); the connector acts on node B with the opposite sign.
CU is reported as 0 if the translational components
are inactive (all K = 0 and no plastic model on components 1-3), CUR likewise for 4-6.
"""
function connector_results(set::ConnectorSet)
    n = length(set.geom)
    nm = length(set.behavior.models)
    trans, rot = _active_groups(set.behavior)
    CUP = zeros(6, n); CUPEQ = zeros(nm, n)
    Fg = zeros(3, n)
    for k in 1:n
        for (mi, m) in enumerate(set.behavior.models)
            up, p = plastic_motion(m, set.trial[k][mi])
            for (a, c) in enumerate(components(m))
                CUP[c, k] = up[a]
            end
            CUPEQ[mi, k] = p
        end
        Fg[:, k] = set.axes[k] * SVector(set.Q[1, k], set.Q[2, k], set.Q[3, k])
    end
    return (; labels = copy(set.labels), node_a = copy(set.node_a), node_b = copy(set.node_b),
            CU = trans ? set.q[1:3, :] : zeros(3, n), CUR = rot ? set.q[4:6, :] : zeros(3, n), CTF = set.Q[1:3, :], CTM = set.Q[4:6, :],
            CUP, CUPEQ, F_global = Fg)
end

"""
    connector_rows(set; time = 0.0) -> Vector{NamedTuple}

One NamedTuple per connector with Abaqus-style columns: `time`, `label`, `node_a`, `node_b`,
`CU1`-`CU3`, `CUR1`-`CUR3`, `CTF1`-`CTF3`, `CTM1`-`CTM3`, `CUP1`-`CUP6` and `CUPEQ1`... (one per
plastic model). See `connector_results`.
"""
function connector_rows(set::ConnectorSet; time::Real = 0.0)
    r = connector_results(set)
    rows = NamedTuple[]
    for k in eachindex(r.labels)
        keys = Symbol[:time, :label, :node_a, :node_b]
        vals = Any[Float64(time), r.labels[k], r.node_a[k], r.node_b[k]]
        for (nm, M) in ((:CU, r.CU), (:CUR, r.CUR), (:CTF, r.CTF), (:CTM, r.CTM), (:CUP, r.CUP), (:CUPEQ, r.CUPEQ))
            for c in 1:size(M, 1)
                push!(keys, Symbol(nm, c)); push!(vals, M[c, k])
            end
        end
        push!(rows, NamedTuple{Tuple(keys)}(Tuple(vals)))
    end
    return rows
end
