# Pinching4 uniaxial component model (Lowes, Mitra, Altoontash; OpenSees Pinching4) for one
# connector component. Concretely typed, isbits state, port of the OpenSees Pinching4 algorithm
# (SetEnvelop, getstate, getstate3/4, updateDmg, commitState folded into `response`).

"""
    Pinching4State

Committed state of one Pinching4 component (all scalars, isbits): current branch `state`
(0 initial, 1 positive envelope, 2 negative envelope, 3 unloading/reloading towards negative,
4 towards positive), last strain/stress and strain rate, branch end points, demand strains,
energy, damage indices (K, D, F), cycle count, damaged elastic stiffnesses and limits, and
the cumulative plastic motion `pcum` (sum of |Δ(strain - stress/k0)|, for output only).
"""
struct Pinching4State
    state::Int
    strain::Float64
    stress::Float64
    rate::Float64
    lowStrain::Float64
    lowStress::Float64
    hghStrain::Float64
    hghStress::Float64
    minDmnd::Float64
    maxDmnd::Float64
    energy::Float64
    gammaK::Float64
    gammaD::Float64
    gammaF::Float64
    nCycle::Float64
    kPosD::Float64
    kNegD::Float64
    uMaxD::Float64
    uMinD::Float64
    gammaKUsed::Float64
    gammaFUsed::Float64
    pcum::Float64
end

"""
    Pinching4(c, p)

Pinching4 hysteresis (pinching, cyclic damage) on connector component `c` (one component).
`p` is the Pinching4 parameter NamedTuple (fields `dmgtype`, `strain1p..4n`, `stress1p..4n`,
`rDispP, rForceP, uForceP, rDispN, rForceN, uForceN`, `gammaK1..4, gammaKLimit`, `gammaD1..4,
gammaDLimit`, `gammaF1..4, gammaFLimit`, `gE`), with the OpenSees Pinching4 meaning. The elastic stiffness of
component `c` in the `ConnectorBehavior` must equal `k0 = stress1p/strain1p`.
Throws an `ArgumentError` unless 0 < strain1p < strain2p < strain3p < strain4p, 0 > strain1n > ... > strain4n,
stress1p > 0 and stress1n < 0.

`response` is a pure function of the committed state and the total component motion `q`.
"""
struct Pinching4 <: AbstractComponentModel
    c::Int
    k0::Float64                   # initial stiffness stress1p/strain1p (positive side)
    k0n::Float64                  # initial stiffness stress1n/strain1n (negative side)
    envPosStrain::SVector{6,Float64}
    envPosStress::SVector{6,Float64}
    envNegStrain::SVector{6,Float64}
    envNegStress::SVector{6,Float64}
    kPos::Float64
    kNeg::Float64
    energyCapacity::Float64
    dmgCyc::Bool
    rDispP::Float64; rForceP::Float64; uForceP::Float64
    rDispN::Float64; rForceN::Float64; uForceN::Float64
    gK::SVector{4,Float64}; gKLimit::Float64
    gD::SVector{4,Float64}; gDLimit::Float64
    gF::SVector{4,Float64}; gFLimit::Float64
end

function Pinching4(c::Integer, p)
    f(s) = Float64(getproperty(p, s))
    sp = SVector(f(:strain1p), f(:strain2p), f(:strain3p), f(:strain4p))
    sn = SVector(f(:strain1n), f(:strain2n), f(:strain3n), f(:strain4n))
    Fp = SVector(f(:stress1p), f(:stress2p), f(:stress3p), f(:stress4p))
    Fn = SVector(f(:stress1n), f(:stress2n), f(:stress3n), f(:stress4n))
    dmg = String(p.dmgtype)
    dmg in ("energy", "cycle") || throw(ArgumentError("dmgtype must be \"energy\" or \"cycle\""))
    (sp[1] > 0 && sp[1] < sp[2] < sp[3] < sp[4]) ||
        throw(ArgumentError("Pinching4: need 0 < strain1p < strain2p < strain3p < strain4p"))
    (sn[1] < 0 && sn[1] > sn[2] > sn[3] > sn[4]) ||
        throw(ArgumentError("Pinching4: need 0 > strain1n > strain2n > strain3n > strain4n"))
    Fp[1] > 0 || throw(ArgumentError("Pinching4: stress1p must be positive"))
    Fn[1] < 0 || throw(ArgumentError("Pinching4: stress1n must be negative"))
    # SetEnvelop
    kp = Fp[1] / sp[1]; kn = Fn[1] / sn[1]
    k = max(kp, kn)
    u = sp[1] > -sn[1] ? 1.0e-4 * sp[1] : -1.0e-4 * sn[1]
    k1 = (Fp[4] - Fp[3]) / (sp[4] - sp[3])
    k2 = (Fn[4] - Fn[3]) / (sn[4] - sn[3])
    ep6 = 1e6 * sp[4]; sp6 = k1 > 0.0 ? Fp[4] + k1 * (ep6 - sp[4]) : 1.1 * Fp[4]
    en6 = 1e6 * sn[4]; sn6 = k2 > 0.0 ? Fn[4] + k2 * (en6 - sn[4]) : 1.1 * Fn[4]
    ePS = SVector(u, sp[1], sp[2], sp[3], sp[4], ep6)
    ePF = SVector(u * k, Fp[1], Fp[2], Fp[3], Fp[4], sp6)
    eNS = SVector(-u, sn[1], sn[2], sn[3], sn[4], en6)
    eNF = SVector(-u * k, Fn[1], Fn[2], Fn[3], Fn[4], sn6)
    kEP = ePF[2] / ePS[2]; kEN = eNF[2] / eNS[2]
    ep = 0.5 * ePS[1] * ePF[1]
    for j in 1:4
        ep += 0.5 * (ePF[j] + ePF[j+1]) * (ePS[j+1] - ePS[j])
    end
    en = 0.5 * eNS[1] * eNF[1]
    for j in 1:4
        en += 0.5 * (eNF[j] + eNF[j+1]) * (eNS[j+1] - eNS[j])
    end
    cap = f(:gE) * max(ep, en)
    return Pinching4(Int(c), kp, kn, ePS, ePF, eNS, eNF, kEP, kEN, cap, dmg == "cycle",
                     f(:rDispP), f(:rForceP), f(:uForceP), f(:rDispN), f(:rForceN), f(:uForceN),
                     SVector(f(:gammaK1), f(:gammaK2), f(:gammaK3), f(:gammaK4)), f(:gammaKLimit),
                     SVector(f(:gammaD1), f(:gammaD2), f(:gammaD3), f(:gammaD4)), f(:gammaDLimit),
                     SVector(f(:gammaF1), f(:gammaF2), f(:gammaF3), f(:gammaF4)), f(:gammaFLimit))
end

components(m::Pinching4) = (m.c,)

function initial_state(m::Pinching4)
    return Pinching4State(0, 0.0, 0.0, 0.0, m.envNegStrain[1], m.envNegStress[1],
                          m.envPosStrain[1], m.envPosStress[1], m.envNegStrain[2], m.envPosStrain[2],
                          0.0, 0.0, 0.0, 0.0, 0.0, m.kPos, m.kNeg, m.envPosStrain[2], m.envNegStrain[2],
                          0.0, 0.0, 0.0)
end

# Plastic motion = strain - stress/k0, with the initial stiffness of the side of the current force.
_k0_side(m::Pinching4, stress) = stress < 0 ? m.k0n : m.k0
plastic_motion(m::Pinching4, st::Pinching4State) = (SVector(st.strain - st.stress / _k0_side(m, st.stress)), st.pcum)

# ---- envelope evaluation ----------------------------------------------------------------
function _posEnvlp(u, D::SVector{6,Float64}, e::SVector{6,Float64})
    k = 0.0; f = 0.0; i = 1
    while k == 0.0 && i <= 5
        if u <= e[i+1]
            k = (D[i+1] - D[i]) / (e[i+1] - e[i])
            f = D[i] + (u - e[i]) * k
        end
        i += 1
    end
    if k == 0.0
        k = (D[6] - D[5]) / (e[6] - e[5])
        f = D[6] + k * (u - e[6])
    end
    return f, k
end

function _negEnvlp(u, D::SVector{6,Float64}, e::SVector{6,Float64})
    k = 0.0; f = 0.0; i = 1
    while k == 0.0 && i <= 5
        if u >= e[i+1]
            k = (D[i] - D[i+1]) / (e[i] - e[i+1])
            f = D[i+1] + (u - e[i+1]) * k
        end
        i += 1
    end
    if k == 0.0
        k = (D[5] - D[6]) / (e[5] - e[6])
        f = D[6] + k * (u - e[6])
    end
    return f, k
end

# 3-segment branch (states 3 and 4): last segment i with u >= s[i] wins
function _branch(s::MVector{4,Float64}, F::MVector{4,Float64}, u)
    k = 0.0; f = 0.0
    for i in 1:3
        if u >= s[i]
            k = (F[i+1] - F[i]) / (s[i+1] - s[i])
            f = F[i] + (u - s[i]) * k
        end
    end
    if k == 0.0
        i = u < s[1] ? 1 : 3
        k = (F[i+1] - F[i]) / (s[i+1] - s[i])
        f = F[i] + (u - s[i]) * k
    end
    return f, k
end

@inline function _third!(s, F)
    du = s[4] - s[1]; df = F[4] - F[1]
    s[2] = s[1] + 0.33 * du; s[3] = s[1] + 0.67 * du
    F[2] = F[1] + 0.33 * df; F[3] = F[1] + 0.67 * df
    return nothing
end

function _getstate3!(s::MVector{4,Float64}, F::MVector{4,Float64}, m::Pinching4, kunload, kNegD,
                     lowStrain, lowStress, minDmnd, envNegD::SVector{6,Float64}, hghStrain, hghStress)
    kmax = max(kunload, kNegD)
    if s[1] * s[4] < 0.0
        s[2] = lowStrain * m.rDispN
        if m.rForceN - m.uForceN > 1e-8
            F[2] = lowStress * m.rForceN
        else
            if minDmnd < m.envNegStrain[4]
                F[2] = min(lowStress * m.uForceN * (1.0 + 1e-6), envNegD[5] * (1.0 + 1e-6))
            else
                F[2] = min(envNegD[4] * m.uForceN * (1.0 + 1e-6), envNegD[5] * (1.0 + 1e-6))
            end
        end
        if (F[2] - F[1]) / (s[2] - s[1]) > kNegD
            s[2] = lowStrain + (F[2] - F[1]) / kNegD
        end
        if s[2] > s[4]
            _third!(s, F)
        else
            F[3] = minDmnd < m.envNegStrain[4] ? m.uForceN * envNegD[5] : m.uForceN * envNegD[4]
            s[3] = hghStrain - (hghStress - F[3]) / kunload
            if s[3] > s[4]
                du = s[4] - s[2]; df = F[4] - F[2]
                s[3] = s[2] + 0.5 * du; F[3] = F[2] + 0.5 * df
            elseif (F[3] - F[2]) / (s[3] - s[2]) > kmax
                _third!(s, F)
            elseif s[3] < s[2] || (F[3] - F[2]) / (s[3] - s[2]) < 0
                if s[3] < 0.0
                    du = s[4] - s[2]; df = F[4] - F[2]
                    s[3] = s[2] + 0.5 * du; F[3] = F[2] + 0.5 * df
                elseif s[2] > 0.0
                    du = s[3] - s[1]; df = F[3] - F[1]
                    s[2] = s[1] + 0.5 * du; F[2] = F[1] + 0.5 * df
                else
                    avg = 0.5 * (F[3] + F[2]); dfr = abs(avg / 100)
                    slope12 = (F[2] - F[1]) / (s[2] - s[1])
                    slope34 = (F[4] - F[3]) / (s[4] - s[3])
                    F[2] = avg - dfr; F[3] = avg + dfr
                    s[2] = s[1] + (F[2] - F[1]) / slope12
                    s[3] = s[4] - (F[4] - F[3]) / slope34
                end
            end
        end
    else
        _third!(s, F)
    end
    checkSlope = F[1] / s[1]
    slope = 0.0
    for i in 1:3
        du = s[i+1] - s[i]; df = F[i+1] - F[i]
        if du < 0.0 || df < 0.0
            _third!(s, F)
            slope = df / du
            break
        end
    end
    if slope > 1e-8 && slope < checkSlope
        s[2] = 0.0; F[2] = 0.0; s[3] = s[4] / 2; F[3] = F[4] / 2
    end
    return nothing
end

function _getstate4!(s::MVector{4,Float64}, F::MVector{4,Float64}, m::Pinching4, kunload, kPosD,
                     lowStrain, lowStress, maxDmnd, envPosD::SVector{6,Float64}, hghStrain, hghStress)
    kmax = max(kunload, kPosD)
    if s[1] * s[4] < 0.0
        s[3] = hghStrain * m.rDispP
        if m.uForceP == 0.0 || (m.rForceP - m.uForceP > 1e-8)
            F[3] = hghStress * m.rForceP
        else
            if maxDmnd > m.envPosStrain[4]
                F[3] = max(hghStress * m.uForceP * (1.0 + 1e-6), envPosD[5] * (1.0 + 1e-6))
            else
                F[3] = max(envPosD[4] * m.uForceP * (1.0 + 1e-6), envPosD[5] * (1.0 + 1e-6))
            end
        end
        if (F[4] - F[3]) / (s[4] - s[3]) > kPosD
            s[3] = hghStrain - (F[4] - F[3]) / kPosD
        end
        if s[3] < s[1]
            _third!(s, F)
        else
            F[2] = maxDmnd > m.envPosStrain[4] ? m.uForceP * envPosD[5] : m.uForceP * envPosD[4]
            s[2] = lowStrain + (-lowStress + F[2]) / kunload
            if s[2] < s[1] || (F[3] - F[2]) / (s[3] - s[2]) > kmax
                _third!(s, F)
            elseif s[3] < s[2] || (F[3] - F[2]) / (s[3] - s[2]) < 0
                if s[2] > 0.0
                    du = s[3] - s[1]; df = F[3] - F[1]
                    s[2] = s[1] + 0.5 * du; F[2] = F[1] + 0.5 * df
                elseif s[3] < 0.0
                    du = s[4] - s[2]; df = F[4] - F[2]
                    s[3] = s[2] + 0.5 * du; F[3] = F[2] + 0.5 * df
                else
                    avg = 0.5 * (F[3] + F[2]); dfr = abs(avg / 100)
                    slope12 = (F[2] - F[1]) / (s[2] - s[1])
                    slope34 = (F[4] - F[3]) / (s[4] - s[3])
                    F[2] = avg - dfr; F[3] = avg + dfr
                    s[2] = s[1] + (F[2] - F[1]) / slope12
                    s[3] = s[4] - (F[4] - F[3]) / slope34
                end
            end
        end
    else
        _third!(s, F)
    end
    checkSlope = F[1] / s[1]
    slope = 0.0
    for i in 1:3
        du = s[i+1] - s[i]; df = F[i+1] - F[i]
        if du < 0.0 || df < 0.0
            _third!(s, F)
            slope = df / du
            break
        end
    end
    if slope > 1e-8 && slope < checkSlope
        s[2] = 0.0; F[2] = 0.0; s[3] = s[4] / 2; F[3] = F[4] / 2
    end
    return nothing
end

"""
    pinching4_step(m, c, strain) -> (stress, tangent, c_new)

One Pinching4 step from the committed state `c` to total strain `strain`, with the commit
folded into the returned state (the reference's setTrialStrain + commitState).
"""
function pinching4_step(m::Pinching4, c::Pinching4State, strain::Float64)
    ePS = m.envPosStrain; ePF = m.envPosStress; eNS = m.envNegStrain; eNF = m.envNegStress
    kPos = m.kPos; kNeg = m.kNeg
    # trial initialisation (committed -> trial)
    Tstate = c.state
    lowS = c.lowStrain; lowF = c.lowStress; hghS = c.hghStrain; hghF = c.hghStress
    TmaxD = c.maxDmnd; TminD = c.minDmnd
    TgF = c.gammaF; TgK = c.gammaK; TgD = c.gammaD
    gKU = c.gammaKUsed; gFU = c.gammaFUsed
    kPosD = c.kPosD; kNegD = c.kNegD
    envPosD = (1.0 - gFU) * ePF
    envNegD = (1.0 - gFU) * eNF
    du = strain - c.strain
    abs(du) < 1e-12 && (du = 0.0)

    # --- getstate: branch selection ---
    cid = du * c.rate <= 0.0
    cis = false; newState = 0
    if strain < lowS || strain > hghS || cid
        if Tstate == 0
            if strain > hghS
                cis = true; newState = 1
                lowS = ePS[1]; lowF = ePF[1]; hghS = ePS[6]; hghF = ePF[6]
            elseif strain < lowS
                cis = true; newState = 2
                lowS = eNS[6]; lowF = eNF[6]; hghS = eNS[1]; hghF = eNF[1]
            end
        elseif Tstate == 1 && du < 0.0
            cis = true
            TmaxD = max(strain - du, TmaxD, c.uMaxD)
            if strain < c.uMinD
                newState = 2
                gFU = c.gammaF
                envNegD = eNF * (1.0 - gFU)
                lowS = eNS[6]; lowF = eNF[6]; hghS = eNS[1]; hghF = eNF[1]
            else
                newState = 3
                lowS = c.uMinD
                gFU = c.gammaF
                envNegD = eNF * (1.0 - gFU)
                lowF = _negEnvlp(c.uMinD, envNegD, eNS)[1]
                hghS = c.strain; hghF = c.stress
            end
            gKU = c.gammaK
            kPosD = kPos * (1.0 - gKU)
        elseif Tstate == 2 && du > 0.0
            cis = true
            TminD = min(c.strain, TminD, c.uMinD)
            if strain > c.uMaxD
                newState = 1
                gFU = c.gammaF
                envPosD = ePF * (1.0 - gFU)
                lowS = ePS[1]; lowF = ePF[1]; hghS = ePS[6]; hghF = ePF[6]
            else
                newState = 4
                lowS = c.strain; lowF = c.stress
                hghS = c.uMaxD
                gFU = c.gammaF
                envPosD = ePF * (1.0 - gFU)
                hghF = _posEnvlp(c.uMaxD, envPosD, ePS)[1]
            end
            gKU = c.gammaK
            kNegD = kNeg * (1.0 - gKU)
        elseif Tstate == 3
            if strain < lowS
                cis = true; newState = 2
                lowS = eNS[6]; hghS = eNS[1]; lowF = envNegD[6]; hghF = envNegD[1]
            elseif strain > c.uMaxD && du > 0.0
                cis = true; newState = 1
                lowS = ePS[1]; lowF = ePF[1]; hghS = ePS[6]; hghF = ePF[6]
            elseif du > 0.0
                cis = true; newState = 4
                lowS = c.strain; lowF = c.stress
                hghS = c.uMaxD
                gFU = c.gammaF
                envPosD = ePF * (1.0 - gFU)
                hghF = _posEnvlp(c.uMaxD, envPosD, ePS)[1]
                gKU = c.gammaK
                kNegD = kNeg * (1.0 - gKU)
            end
        elseif Tstate == 4
            if strain > hghS
                cis = true; newState = 1
                lowS = ePS[1]; lowF = envPosD[1]; hghS = ePS[6]; hghF = envPosD[6]
            elseif strain < c.uMinD && du < 0.0
                cis = true; newState = 2
                lowS = eNS[6]; lowF = envNegD[6]; hghS = eNS[1]; hghF = envNegD[1]
            elseif du < 0.0
                cis = true; newState = 3
                lowS = c.uMinD
                gFU = c.gammaF
                envNegD = eNF * (1.0 - gFU)
                lowF = _negEnvlp(c.uMinD, envNegD, eNS)[1]
                hghS = c.strain; hghF = c.stress
                gKU = c.gammaK
                kPosD = kPos * (1.0 - gKU)
            end
        end
    end
    cis && (Tstate = newState)

    # --- stress and tangent on the selected branch ---
    Tstress = 0.0; Ttan = 0.0
    if Tstate == 0
        Ttan = ePF[1] / ePS[1]
        Tstress = Ttan * strain
    elseif Tstate == 1
        Tstress, Ttan = _posEnvlp(strain, envPosD, ePS)
    elseif Tstate == 2
        Tstress, Ttan = _negEnvlp(strain, envNegD, eNS)
    elseif Tstate == 3
        kunload = hghS < 0.0 ? kNegD : kPosD
        s3 = MVector{4,Float64}(lowS, 0.0, 0.0, hghS)
        F3 = MVector{4,Float64}(lowF, 0.0, 0.0, hghF)
        _getstate3!(s3, F3, m, kunload, kNegD, lowS, lowF, TminD, envNegD, hghS, hghF)
        Tstress, Ttan = _branch(s3, F3, strain)
    else
        kunload = lowS < 0.0 ? kNegD : kPosD
        s4 = MVector{4,Float64}(lowS, 0.0, 0.0, hghS)
        F4 = MVector{4,Float64}(lowF, 0.0, 0.0, hghF)
        _getstate4!(s4, F4, m, kunload, kPosD, lowS, lowF, TmaxD, envPosD, hghS, hghF)
        Tstress, Ttan = _branch(s4, F4, strain)
    end

    # --- energy and damage (updateDmg) ---
    Tenergy = c.energy + 0.5 * (Tstress + c.stress) * du
    elasticE = strain > 0.0 ? 0.5 * Tstress / kPosD * Tstress : 0.5 * Tstress / kNegD * Tstress
    umaxAbs = max(TmaxD, -TminD)
    uultAbs = max(ePS[5], -eNS[5])
    TnCycle = c.nCycle + abs(du) / (4 * umaxAbs)
    if abs(strain) < uultAbs
        if Tenergy < m.energyCapacity
            ratio = umaxAbs / uultAbs
            TgK = m.gK[1] * ratio^m.gK[3]
            TgD = m.gD[1] * ratio^m.gD[3]
            TgF = m.gF[1] * ratio^m.gF[3]
            if Tenergy > elasticE && !m.dmgCyc
                tes = (Tenergy - elasticE) / m.energyCapacity
                TgK += m.gK[2] * tes^m.gK[4]
                TgD += m.gD[2] * tes^m.gD[4]
                TgF += m.gF[2] * tes^m.gF[4]
            elseif m.dmgCyc
                TgK += m.gK[2] * TnCycle^m.gK[4]
                TgD += m.gD[2] * TnCycle^m.gD[4]
                TgF += m.gF[2] * TnCycle^m.gF[4]
            end
            kminP = _posEnvlp(TmaxD, envPosD, ePS)[1] / TmaxD
            kminN = _negEnvlp(TminD, envNegD, eNS)[1] / TminD
            kmin = max(kminP / kPos, kminN / kNeg)
            gLim = max(0.0, 1.0 - kmin)
            TgK = min(min(TgK, m.gKLimit), gLim)
            TgD = min(TgD, m.gDLimit)
            TgF = min(TgF, m.gFLimit)
        else
            kminP = _posEnvlp(TmaxD, envPosD, ePS)[1] / TmaxD
            kminN = _negEnvlp(TminD, envNegD, eNS)[1] / TminD
            kmin = max(kminP / kPos, kminN / kNeg)
            gLim = max(0.0, 1.0 - kmin)
            TgK = min(m.gKLimit, gLim)
            TgD = min(TgD, m.gDLimit)
            TgF = min(TgF, m.gFLimit)
        end
    end

    # --- commitState ---
    rate = abs(du) > 1e-12 ? du : c.rate
    up_old = c.strain - c.stress / _k0_side(m, c.stress)
    up_new = strain - Tstress / _k0_side(m, Tstress)
    cnew = Pinching4State(Tstate, strain, Tstress, rate, lowS, lowF, hghS, hghF, TminD, TmaxD, Tenergy,
                          TgK, TgD, TgF, TnCycle, kPos * (1.0 - gKU), kNeg * (1.0 - gKU),
                          TmaxD * (1.0 + TgD), TminD * (1.0 + TgD), gKU, gFU,
                          c.pcum + abs(up_new - up_old))
    return Tstress, Ttan, cnew
end

function response(m::Pinching4, k::SVector{1,Float64}, q::SVector{1,Float64}, st::Pinching4State)
    abs(k[1] - m.k0) <= 1e-8 * m.k0 ||
        throw(ArgumentError("Pinching4 on component $(m.c): the elastic stiffness $(k[1]) must equal k0 = stress1p/strain1p = $(m.k0)"))
    F, Kt, st_new = pinching4_step(m, st, q[1])
    return SVector(F), SMatrix{1,1,Float64}(Kt), st_new
end
