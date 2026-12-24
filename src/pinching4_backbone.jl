# Pinching4 backbone -> Abaqus-style CONN3D2 tabular plasticity.

"""
    pinching4_hardening(p) -> (k0, TabularHardening)

Converts a symmetric Pinching4 backbone to Abaqus-style CONN3D2 tabular hardening: `k0 = stress1p/strain1p`,
`F = stress1p..stress4p`, plastic motion `up = strain_i - F_i/k0` with `up[1] = 0`. `p` is a
Pinching4 parameter NamedTuple (or any object with the fields `strain1p..strain4p`,
`stress1p..stress4p`, `stress1n`, `strain4n`). The backbone must be symmetric.

    k0 = stress1p / strain1p
    F  = (stress1p, ..., stress4p)
    up = strain_i - F_i / k0   (plastic motion at point i),   up[1] = 0

Use with `Plasticity(c, h)` / `CoupledPlasticity((1, 3), h)` for the isotropic-hardening
CONN3D2 equivalent (no pinching, no damage).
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
    return k0, TabularHardening(F, up)
end
