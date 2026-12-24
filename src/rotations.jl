# Rotation utilities, written generically so that ForwardDiff duals pass through.

"Skew-symmetric matrix [v]× with [v]× w = v × w."
@inline function skewmat(v::AbstractVector)
    T = eltype(v); z = zero(T)
    return SMatrix{3,3,T,9}(z, v[3], -v[2], -v[3], z, v[1], v[2], -v[1], z)
end

"""
    expmap(θ) -> SMatrix{3,3}

Rotation matrix exp([θ]×) = I + a S + b S². The series branch for t = θ·θ < 1e-8 is
mandatory: the derivative of √t is NaN at t = 0.
"""
@inline function expmap(θ::AbstractVector)
    T = eltype(θ)
    t = θ[1]^2 + θ[2]^2 + θ[3]^2
    if t < 1e-8
        a = 1 - t / 6 + t^2 / 120
        b = 1 / 2 - t / 24 + t^2 / 720
    else
        s = sqrt(t)
        a = sin(s) / s
        b = (1 - cos(s)) / t
    end
    S = skewmat(θ)
    return one(SMatrix{3,3,T,9}) + a * S + b * (S * S)
end

"Cardan (x-y-z) rotation matrix Rx(φ1) Ry(φ2) Rz(φ3)."
@inline function cardan_matrix(φ::AbstractVector)
    s1, c1 = sincos(φ[1]); s2, c2 = sincos(φ[2]); s3, c3 = sincos(φ[3])
    return SMatrix{3,3}(c2 * c3,                c1 * s3 + s1 * s2 * c3,  s1 * s3 - c1 * s2 * c3,
                        -c2 * s3,               c1 * c3 - s1 * s2 * s3,  s1 * c3 + c1 * s2 * s3,
                        s2,                     -s1 * c2,                c1 * c2)
end

"""
    cardan_angles(R) -> SVector{3}

Inverse of `cardan_matrix`: φ2 = asin(R13), φ1 = atan(-R23, R33), φ3 = atan(-R12, R11).
Throws near the gimbal singularity |cos φ2| < 1e-6, warns once if |φ2| > 1.2.
See also `cardan_angles(R, φ0)` for angles relative to a reference.
"""
@inline function cardan_angles(R::AbstractMatrix)
    c2 = sqrt(R[2, 3]^2 + R[3, 3]^2)
    c2 < 1e-6 && throw(DomainError(c2, "Cardan angles are singular (|φ2| ≈ π/2); the connector rotation is too large"))
    x = R[1, 3]
    x = x > 1 ? one(x) : (x < -1 ? -one(x) : x)
    φ2 = asin(x)
    abs(φ2) > 1.2 && @warn "Cardan angle |φ2| > 1.2 rad: close to gimbal singularity" maxlog = 1
    φ1 = atan(-R[2, 3], R[3, 3])
    φ3 = atan(-R[1, 2], R[1, 1])
    return SVector(φ1, φ2, φ3)
end

"""
    cardan_angles(R, φ0) -> SVector{3}

Cardan angles of `R` relative to the reference angles `φ0`, i.e. `cardan_angles(R) - φ0`
with the angles 1 and 3 evaluated inside the `atan`, so that there is no 2π wrap when `φ0`
is near ±π. Same singularity checks as `cardan_angles(R)`.
"""
@inline function cardan_angles(R::AbstractMatrix, φ0::AbstractVector)
    c2 = sqrt(R[2, 3]^2 + R[3, 3]^2)
    c2 < 1e-6 && throw(DomainError(c2, "Cardan angles are singular (|φ2| ≈ π/2); the connector rotation is too large"))
    x = R[1, 3]
    x = x > 1 ? one(x) : (x < -1 ? -one(x) : x)
    φ2 = asin(x)
    abs(φ2) > 1.2 && @warn "Cardan angle |φ2| > 1.2 rad: close to gimbal singularity" maxlog = 1
    return SVector(_atan_rel(-R[2, 3], R[3, 3], φ0[1]), φ2 - φ0[2], _atan_rel(-R[1, 2], R[1, 1], φ0[3]))
end

# atan(y, x) - φ0, evaluated as the angle of (x, y) rotated by -φ0
@inline function _atan_rel(y, x, φ0)
    s, c = sincos(φ0)
    return atan(y * c - x * s, x * c + y * s)
end
