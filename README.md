# ConnectorElement.jl

A [Ferrite.jl](https://github.com/Ferrite-FEM/Ferrite.jl) equivalent of the Abaqus `CONN3D2`
connector (CARTESIAN + CARDAN): two nodes with six dofs each (`u`, `θ`), six connector components
(three translational and three rotational springs), elastic plus tabular isotropic-hardening
plasticity (single components or coupled groups), and three axes types: `LargeRotations()` (axes
follow node A exactly), `SmallRotations()` (linearised) and `FixedAxes()` (axes fixed in space).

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

## Kinematics

| type | relative motion q |
|---|---|
| `LargeRotations()` (default, finite) | `q_t = E0ᵀ(R_Aᵀ(D + u_B − u_A) − D)`, `φ = cardan(E0ᵀ R_Aᵀ R_B E0b) − cardan(E0ᵀ E0b)` |
| `SmallRotations()` | `q_t = E0ᵀ(u_B − u_A + D × θ_A)`, `φ = E0ᵀ(θ_B − θ_A)` |
| `FixedAxes()` | `q_t = E0ᵀ(u_B − u_A)`, `φ = E0ᵀ(θ_B − θ_A)` (not moment-balanced if `D ≠ 0`) |

`R = exp([θ]×)` (the `θ` dofs are rotation vectors). Element force `fe = JᵀQ`, tangent
`Ke = JᵀCJ + G` with `J = ∂q/∂d` and `G` the geometric term, both from ForwardDiff
(`LargeRotations(geometric_stiffness = false)` drops `G`).

## Pinching4

Two ways to use a Pinching4 backbone for a fastener (components 1 and 3, in-plane):

1. **Abaqus-equivalent isotropic hardening (CONN3D2 tabular plasticity).** `pinching4_hardening(p)` converts
   the (symmetric) backbone to an Abaqus-style `*Connector Hardening, definition=TABULAR` table:
   `k0 = stress1p/strain1p`, `F = (stress1p..stress4p)`, plastic motion `up = strain_i − F_i/k0` with
   `up[1] = 0`. It returns `(k0, TabularHardening)`; use it with `CoupledPlasticity((1, 3), h)` (radial
   potential, no pinching, no damage).
2. **True Pinching4 hysteresis (pinching, cyclic damage).** `Pinching4(c, p)` is a one-component model,
   a concretely typed port of the OpenSees Pinching4 logic with an isbits `Pinching4State`; `response`
   is a pure function of the committed state and the total motion `q` (commit folded into the returned
   state, so Newton cut-backs work). Use one instance per component (independent components; a
   radially coupled Pinching4 is not implemented). The elastic stiffness of that component must equal `k0`
   (checked, clear error otherwise). CUP / CUPEQ report `strain − stress/k0` and its cumulative absolute
   change. A monotonic Pinching4 equals `Plasticity(c, h)` up to the last backbone point.

```julia
k0, h = pinching4_hardening(p)                       # p = Pinching4 NamedTuple
b = ConnectorBehavior(elastic = (k0, 2.9e7, k0, 5e3, 2e3, 5e3),
                      plastic = (Pinching4(1, p), Pinching4(3, p)))      # true Pinching4
b_abq = ConnectorBehavior(elastic = (k0, 2.9e7, k0, 5e3, 2e3, 5e3),
                          plastic = CoupledPlasticity((1, 3), h))        # CONN3D2 equivalent
```

Reference histories from an independent implementation of the OpenSees Pinching4 logic are in `test/data/`; the agreement is
at rounding level (≤ 1e-9 relative is the test tolerance).

### Stiff LargeRotations connector as an exact rigid link

A `LargeRotations()` connector with very stiff elastic components (e.g. `(1e12, 1e12, 1e12, 1e10, 1e10, 1e10)`)
whose `node_a` is the master and `node_b` the slave is an exact rigid link at finite rotation (the
connector axes follow node A and `q` is measured in them), with a penalty error of about `1e-5` relative.
The linearised `rigid_link!` of small-rotation shell codes is not exact at finite rotation.

### Cardan singularity

The rotational components use Cardan x-y-z angles, which are singular at `φ2 = ±90°` (a warning is
issued beyond 1.2 rad). For general use put the fastener axis on local 1 or 3 (not on local 2, whose
twist is the singular angle), and keep the rotation about local 2 well below 90°.

## Notes

- Exported names do not clash with QuadShellFiniteElement (`assemble_connectors!`,
  `commit_connectors!`, `restore_connectors!`). The skew matrix is `skewmat` (`skew` is Tensors').
- Other component models can be added by implementing `components`,
  `initial_state` and `response` (see `src/behaviors.jl`).
- Tests: `julia --project=. -e 'using Pkg; Pkg.test()'`; example: `julia --project=test examples/two_node_demo.jl`.
- License: MIT (copied from QuadShellFiniteElement.jl).
