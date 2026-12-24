"""
    TabularHardening(F, p)

Piecewise-linear isotropic hardening: yield force `F[i]` at accumulated plastic motion `p[i]`
(Abaqus *Connector Hardening, tabular). Constant beyond the last point.
"""
struct TabularHardening
    F::Vector{Float64}
    p::Vector{Float64}
    function TabularHardening(F, p)
        length(F) == length(p) || throw(ArgumentError("F and p must have equal length"))
        isempty(F) && throw(ArgumentError("empty hardening table"))
        p[1] == 0 || throw(ArgumentError("p[1] must be 0"))
        all(diff(p) .> 0) || throw(ArgumentError("p must be strictly increasing"))
        all(>(0), F) || throw(ArgumentError("F must be positive"))
        return new(collect(Float64, F), collect(Float64, p))
    end
end

"Yield force and slope at the plastic motion p (constant beyond the last point)."
function yield_force(h::TabularHardening, p)
    F = h.F; pp = h.p
    n = length(F)
    (n == 1 || p >= pp[end]) && return F[end], 0.0
    i = max(searchsortedlast(pp, p), 1)
    H = (F[i+1] - F[i]) / (pp[i+1] - pp[i])
    return F[i] + H * (p - pp[i]), H
end

"Smallest hardening slope (including the zero slope beyond the table)."
function min_slope(h::TabularHardening)
    length(h.F) == 1 && return 0.0
    return min(0.0, minimum(diff(h.F) ./ diff(h.p)))
end
