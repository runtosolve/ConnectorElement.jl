# Two-node demo: one CONN3D2-style connector between node A and node B; B gets a prescribed
# finite rotation about z and a translation along x; the remaining dofs of B are
# solved by Newton iteration. Run with:  julia --project=test examples/two_node_demo.jl
using Ferrite, LinearAlgebra, SparseArrays, ConnectorElement

grid = Grid([Line((1, 2))], [Node((0.0, 0.0, 0.0)), Node((10.0, 0.0, 0.0))])
addnodeset!(grid, "A", Set([1])); addnodeset!(grid, "B", Set([2]))
dh = DofHandler(grid)
add!(dh, :u, Lagrange{RefLine,1}()^3)
add!(dh, :θ, Lagrange{RefLine,1}()^3)
close!(dh)

# elastic stiffnesses + coupled plasticity in the (1,3) force plane
h = TabularHardening([415.58, 1038.952, 831.161, 419.019], [0.0, 0.108379, 0.27567, 0.722158])
behavior = ConnectorBehavior(name = "demo", elastic = (58214.726, 2.9e7, 58214.726, 1e5, 1e5, 1e5),
                             plastic = CoupledPlasticity((1, 3), h))
set = ConnectorSet("demo", behavior, dh, [1], [2]; kinematics = LargeRotations())

sp = init_sparsity_pattern(dh)
add_connector_entries!(sp, set)
K = allocate_matrix(sp)

# node A: u fixed, θ_z = 0.05 rad (the connector axes follow A); node B: u_x = 0.02 and
# θ_z = 0.5 rad prescribed (a finite relative rotation), the other dofs free
ch = ConstraintHandler(dh)
for c in 1:3
    add!(ch, Dirichlet(:u, getnodeset(grid, "A"), (x, t) -> 0.0, [c]))
    c == 3 || add!(ch, Dirichlet(:θ, getnodeset(grid, "A"), (x, t) -> 0.0, [c]))
end
add!(ch, Dirichlet(:u, getnodeset(grid, "B"), (x, t) -> 0.02t, [1]))
add!(ch, Dirichlet(:θ, getnodeset(grid, "B"), (x, t) -> 0.5t, [3]))
add!(ch, Dirichlet(:θ, getnodeset(grid, "A"), (x, t) -> 0.05t, [3]))
close!(ch)

u = zeros(ndofs(dh)); f = zeros(ndofs(dh))
nsteps = 5
for step in 1:nsteps
    update!(ch, step / nsteps); apply!(u, ch)
    its = 0
    while true
        fill!(K.nzval, 0.0); fill!(f, 0.0)
        assemble_connectors!(K, f, set, u)
        r = copy(f); apply_zero!(K, r, ch)
        norm(r) < 1e-9 && break
        u .-= K \ r
        its += 1
        its > 25 && error("no convergence")
    end
    commit_connectors!(set)
    println("step $step: iterations = $its")
    if step == nsteps
        println("q (CU, CUR)  = ", round.(set.q[:, 1]; sigdigits = 6))
        println("Q (CTF, CTM) = ", round.(set.Q[:, 1]; sigdigits = 6))
        println("plastic p    = ", set.committed[1][1].p)
    end
end
