# ConnectorElement.jl

A [Ferrite.jl](https://github.com/Ferrite-FEM/Ferrite.jl) equivalent of the Abaqus `CONN3D2`
connector (CARTESIAN + CARDAN): two nodes with six dofs each (`u`, `θ`), six connector components
(three translational and three rotational springs), elastic plus tabular isotropic-hardening
plasticity (single components or coupled groups), and three axes types: `LargeRotations()` (axes
follow node A exactly), `SmallRotations()` (linearized) and `FixedAxes()` (axes fixed in space).

**Documentation:** [interactive explainer](https://runtosolve.github.io/ConnectorElement.jl/) (3D view of
the three axes types, the six springs, plasticity and the Newton loop; source in `docs/index.html`).

```julia
using Ferrite, ConnectorElement

h = TabularHardening([415.58, 1038.952, 831.161, 419.019], [0.0, 0.108379, 0.27567, 0.722158])
b = ConnectorBehavior(elastic = (58214.726, 2.9e7, 58214.726, 0, 0, 0),
                      plastic = CoupledPlasticity((1, 3), h))
set = ConnectorSet("fastener", b, dh, node_a, node_b; kinematics = LargeRotations())

add_connector_entries!(sp, set)               # sparsity
assemble_connectors!(K, f, set, u)            # tangent and internal force
commit_connectors!(set)                       # after the last assembly at an accepted u
restore_connectors!(set)                      # cut-back
connector_rows(set; time = t)                 # Abaqus-style output rows
```

`node_a` and `node_b` are node numbers (an `Int` or vectors of `Int`, one pair per connector) and
`dh` is a Ferrite `DofHandler` with the 3-component fields `:u` and `:θ` (other field names can be
given through a `NodeDofMap(dh; u = :myu, θ = :myθ)` and the `ConnectorSet` method taking it). See
`?ConnectorSet` for the keywords (`orientation`, `orientation_b`, `kinematics`, `labels`).

## Kinematics

| type | relative motion q |
|---|---|
| `LargeRotations()` (default, finite) | `q_t = E0ᵀ(R_Aᵀ(D + u_B − u_A) − D)`, `φ = cardan(E0ᵀ R_Aᵀ R_B E0b) − cardan(E0ᵀ E0b)` |
| `SmallRotations()` | exact linearization of `LargeRotations()` at zero displacement: `q_t = E0ᵀ(u_B − u_A + D × θ_A)`, `φ = E0ᵀ(θ_B − θ_A)` when `orientation_b = orientation`, otherwise `φ = T(φ0)⁻¹ E0ᵀ(θ_B − θ_A)` (Cardan reference angles `φ0`) |
| `FixedAxes()` | `q_t = E0ᵀ(u_B − u_A)`, `φ = E0ᵀ(θ_B − θ_A)` (not moment-balanced if `D ≠ 0`); rotations are measured in the initial axes of node A and `orientation_b` is not used |

`R = exp([θ]×)` (the `θ` dofs are rotation vectors). Element force `fe = JᵀQ`, tangent
`Ke = JᵀCJ + G` with `J = ∂q/∂d` and `G` the geometric term, both from ForwardDiff
(`LargeRotations(geometric_stiffness = false)` drops `G`).

## Plasticity and return-mapping failures

If the return mapping of a plasticity model does not converge (or its derivative vanishes), a
`ReturnMappingError` is thrown instead of returning a state that violates the yield condition. A
nonlinear solver can catch it and cut the step back (then call `restore_connectors!`).

## Pinching4

Two ways to use a Pinching4 backbone for a fastener (e.g. the two shear components, 1 and 3):

1. **Abaqus-equivalent isotropic hardening (CONN3D2 tabular plasticity).** `pinching4_hardening(p)` converts
   the (symmetric) backbone to an Abaqus-style `*Connector Hardening, definition=TABULAR` table:
   `k0 = stress1p/strain1p`, `F = (stress1p..stress4p)`, plastic motion `up = strain_i − F_i/k0` with
   `up[1] = 0`. It returns `(k0, TabularHardening)`; use it with `CoupledPlasticity((1, 3), h)` (radial
   potential, no pinching, no damage). It needs only the backbone fields and throws an `ArgumentError` for
   backbones it cannot convert (e.g. a zero stress at point 4).
2. **True Pinching4 hysteresis (pinching, cyclic damage).** `Pinching4(c, p)` is a one-component model,
   a concretely typed port of the OpenSees Pinching4 logic with an isbits `Pinching4State`; `response`
   is a pure function of the committed state and the total motion `q` (commit folded into the returned
   state, so Newton cut-backs work). `p` must contain the full OpenSees parameter set, including
   `dmgtype` (see `src/pinching4.jl` for the field list). Use one instance per component (independent
   components; a radially coupled Pinching4 is not implemented). The elastic stiffness of that component
   must equal `k0` (checked, clear error otherwise). CUP / CUPEQ report `strain − stress/k0` (with the
   initial stiffness of the side of the current force) and its cumulative absolute change. A monotonic
   Pinching4 equals `Plasticity(c, h)` up to the last backbone point.

```julia
k0, h = pinching4_hardening(p)                       # p = Pinching4 NamedTuple
b = ConnectorBehavior(elastic = (k0, 2.9e7, k0, 5e3, 2e3, 5e3),
                      plastic = (Pinching4(1, p), Pinching4(3, p)))      # true Pinching4
b_abq = ConnectorBehavior(elastic = (k0, 2.9e7, k0, 5e3, 2e3, 5e3),
                          plastic = CoupledPlasticity((1, 3), h))        # CONN3D2 equivalent
```

Reference histories from an independent implementation of the OpenSees Pinching4 logic are in `test/data/`; the
tests compare against them with a tolerance of 1e-9 (relative to the largest reference force).

## Stiff LargeRotations connector as an exact rigid link

A `LargeRotations()` connector with very stiff elastic components (e.g. `(1e12, 1e12, 1e12, 1e10, 1e10, 1e10)`)
whose `node_a` is the master and `node_b` the slave is an exact rigid link at finite rotation (the
connector axes follow node A and `q` is measured in them); the penalty error decreases as the
stiffness increases. A small-rotation (linearized) rigid link, as used in many shell codes, is not
exact at finite rotation.

## Cardan singularity

The rotational components use Cardan x-y-z angles, which are singular at `φ2 = ±90°` (a warning is
issued beyond 1.2 rad). For general use put the connector's axial direction on local 1 or 3 (not on local 2, whose
twist is the singular angle), and keep the rotation about local 2 well below 90°.

## Notes

- The skew matrix is `skewmat` (`skew` is Tensors').
- Other component models can be added by subtyping `AbstractComponentModel` and implementing
  `components`, `initial_state`, `response` and `plastic_motion` (extend them as
  `ConnectorElement.response` etc.; see `src/behaviors.jl`). No hardening table is needed.
- Tests: `julia --project=. -e 'using Pkg; Pkg.test()'`; example: `julia --project=test examples/two_node_demo.jl` (Julia ≥ 1.11).
- License: MIT.
