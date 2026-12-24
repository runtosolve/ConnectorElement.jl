"""
    ConnectorElement

Two-node connector element for Ferrite.jl (translational springs plus Cardan-angle rotational springs): two nodes with
6 dofs each (u, θ), six connector components (three translational and three rotational
springs) with elastic response plus tabular isotropic-hardening plasticity, and connector
axes that follow node A by default (`LargeRotations`), with `SmallRotations` and `FixedAxes`
as cheaper options.

Equations (d = [u_A; θ_A; u_B; θ_B], D = X_B - X_A, E0 = local axes at A, R_A = exp(θ_A)):

    LargeRotations (default, finite): q_t = E0' (R_A' (D + u_B - u_A) - D)
                                      φ   = cardan(E0' R_A' R_B E0b) - cardan(E0' E0b)
    SmallRotations:                   q_t = E0' (u_B - u_A + D × θ_A),  φ = E0' (θ_B - θ_A)
    FixedAxes:                        q_t = E0' (u_B - u_A),            φ = E0' (θ_B - θ_A)

    Q, C = response of the behavior at q   (work-conjugate forces/moments and tangent dQ/dq)
    f_e  = J' Q,   K_e = J' C J + G,   J = ∂q/∂d,   G = ∂²(Q̄·q)/∂d²  (Q̄ fixed)

Plasticity: radial return on the potential sqrt(Σ (F_i/R_i)²) with tabular hardening
Fy(p) and a consistent tangent (see `behaviors.jl`).
"""
module ConnectorElement

using LinearAlgebra
using SparseArrays
using StaticArrays
using ForwardDiff
using Ferrite

include("rotations.jl")
include("hardening.jl")
include("behaviors.jl")
include("pinching4_backbone.jl")
include("pinching4.jl")
include("kinematics.jl")
include("connector_set.jl")
include("output.jl")

export skewmat, expmap, cardan_matrix, cardan_angles
export TabularHardening, yield_force
export AbstractComponentModel, Plasticity, CoupledPlasticity, PlasticState, ReturnMappingError
export Pinching4, Pinching4State, pinching4_hardening
export ConnectorBehavior, connector_response, components, initial_state, response, plastic_motion
export AbstractKinematics, FixedAxes, SmallRotations, LargeRotations
export Geom, relative_motion, element_force_tangent
export NodeDofMap, ConnectorSet, connector_dofs, add_connector_entries!, assemble_connectors!,
       commit_connectors!, restore_connectors!, element_response
export connector_results, connector_rows

end # module
