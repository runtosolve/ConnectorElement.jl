# Pinching4 backbone -> Abaqus-style CONN3D2 tabular plasticity.

"""
    pinching4_hardening(p) -> (k0, TabularHardening)

Converts a symmetric Pinching4 backbone to Abaqus-style CONN3D2 tabular hardening (use it with
`Plasticity(c, h)` or `CoupledPlasticity((1, 3), h)`; no pinching, no damage):

    k0 = stress1p / strain1p
    F  = (stress1p, ..., stress4p)
    up = strain_i - F_i / k0   (plastic motion at point i),   up[1] = 0

`p` is a Pinching4 parameter NamedTuple (or any object with the fields `strain1p..strain4p`,
`stress1p..stress4p`, `stress1n`, `strain4n`); only the backbone is needed. The code checks
`stress1n == -stress1p` and `strain4n == -strain4p` (it does not compare the intermediate
negative points). Throws an `ArgumentError` if the backbone cannot be converted, e.g. a
zero or negative stress at a point (F must be positive) or plastic motions that do not
increase strictly.
"""
function pinching4_hardening(p)
    (p.stress1n == -p.stress1p && p.strain4n == -p.strain4p) ||
        throw(ArgumentError("pinching4_hardening: the backbone must be symmetric (stress1n = -stress1p, strain4n = -strain4p)"))
    return _positive_backbone_hardening(p)
end

function _positive_backbone_hardening(p)
    s = [p.strain1p, p.strain2p, p.strain3p, p.strain4p]
    F = [p.stress1p, p.stress2p, p.stress3p, p.stress4p]
    k0 = F[1] / s[1]
    up = s .- F ./ k0
    up[1] = 0.0
    try
        return k0, TabularHardening(F, up)
    catch err
        err isa ArgumentError || rethrow()
        throw(ArgumentError("pinching4_hardening: the backbone cannot be converted to tabular hardening " *
                            "(all stresses must be positive and strain_i - stress_i/k0 strictly increasing): " * err.msg))
    end
end
