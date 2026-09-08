# Aerodynamics: method, units and validation

The new aerodynamic module solves an isothermal, constant-viscosity,
weakly compressible approximation to low-Mach three-dimensional viscous flow.
It is a custom CUDA D3Q19 two-relaxation-time lattice Boltzmann implementation;
it does not call a CPU CFD package or require server-side OpenGL. WebGL presents
the computed Eulerian fields and does not advance their physics.

This first implementation is suitable for resolved low-Reynolds-number
validation and demonstrations. It is not an aircraft-design, high-speed,
transition/turbulence, thermal, multiphase or aeroelastic solver. Sphere and
foil cases are **periodic recirculating ducts, not open wind tunnels**.

## Numerical method

The nineteen velocities comprise the rest vector, six axis directions and
twelve face diagonals. Their weights are 1/3, 1/18 and 1/36, respectively;
the lattice sound-speed squared is 1/3. Opposite-direction even and odd
populations relax separately:

```
nu_L = nu_SI * dt / dx^2
tau_even = 1/2 + 3*nu_L
(tau_even - 1/2)*(tau_odd - 1/2) = 3/16
omega_even = 1/tau_even; omega_odd = 1/tau_odd
```

The second-order equilibrium is
`w_i*rho*(1 + 3*c_i.u + 4.5*(c_i.u)^2 - 1.5*u.u)`.
TRT gives the non-hydrodynamic odd modes a relaxation rate independent of
viscosity. The fixed product is checked with plane Poiseuille flow at three
viscosities; no claim of viscosity-independent accuracy for arbitrary curved
voxel boundaries follows from that plane-wall test. The underlying method is
described by [Ginzburg, Verhaeghe and d'Humières (2008)](https://doc.global-sci.org/uploads/admin/article_pdf/20200723/3f11f5c9e96890cca5fcc3c60f5e84c0.pdf).

Body acceleration uses the Guo source with force density `F=rho*a`:

```
Phi_i = w_i*rho*[3*c_i.a + 9*(c_i.u)*(c_i.a) - 3*u.a]
u = sum_i(c_i*f_i)/rho + a/2
```

Even and odd source components receive their own `(1-omega/2)` factors.
This includes both the force-dependent second moment and the half-force
macroscopic velocity shift; omitting either changes the recovered momentum
equation. See [Guo, Zheng and Shi (2002)](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.65.046308)
and the [lbmpy research software's force-model equations](https://pycodegen.pages.i10git.cs.fau.de/lbmpy/sphinx/forcemodels.html).

Populations are stored as `h_i=f_i-w_i` to avoid subtracting the order-one
equilibrium background when measuring small pressure or momentum changes.
The rest population closes the local conserved zeroth moment after collision;
this is the TRT rest collision evaluated through mass conservation, not a
global mass rescale or velocity clamp. Storage and collision are FP32;
diagnostic mass and kinetic-energy sums use FP64 block reductions.

Two persistent structure-of-arrays buffers support a fused pull-stream/collide
kernel, one thread per lattice cell, with no in-place streaming race. Half-way
bounce-back reflects incoming solid links from the opposite outgoing
population of the same fluid node. Macroscopic fields are also resident on
the GPU. No field readback or allocation occurs inside the stepping loop.
Each `advance` batch reads back only a small reduced diagnostic record.
Preview packing is a separate operation with a reusable buffer.

Post-collision initialization includes half the source, so the explicitly
reported `t=0` physical velocity is the requested initial condition, and the
first forced step starts at the correct full-step velocity. Diagnostics and
sampling do not modify populations or advance time. The regression suite
requires identical future field bytes after one 37-step batch versus 37
single steps with diagnostics between them.

## SI mapping and admissibility

Inputs and output positions, velocities, times, density and pressure use SI.
Internally one cell and one step are unit lattice length and time.

| Quantity | Mapping |
| --- | --- |
| Velocity | `u_SI = u_L * dx/dt` |
| Acceleration | `a_L = a_SI * dt^2/dx` |
| Kinematic viscosity | `nu_L = nu_SI * dt/dx^2` |
| Density | `rho_SI = rho_reference * rho_L` |
| Gauge pressure | `p = (rho_L-1) * rho_reference * (dx/dt)^2/3` |
| Mach indicator | `Ma_L = sqrt(3)*max(abs(u_L))` |
| Reynolds number | `Re = abs(U_reference)*L/nu_SI` |

The numerical sound speed `dx/(sqrt(3)*dt)` is not an assertion about the
physical speed of sound in air. The mapping reproduces low-Mach viscous
dynamics, not acoustic propagation or thermodynamics of a particular gas.
Gauge pressure is relative to the configured reference density; it is not
absolute atmospheric pressure.

Native creation rejects nonfinite values, grids outside 8..512 cells per
axis, more than 16,777,216 cells, or the following conditions:

- `tau_even` outside 0.51..2.0, or reference lattice Mach above 0.15.
- Any lattice acceleration component above `1e-4` in magnitude.
- Nonzero acceleration in periodic shear/vortex cases, or transverse
  acceleration in channel cases.
- A predicted unobstructed steady channel centerline Mach above 0.15.
- Unsupported SI ranges: `dx` 1e-9..1e3 m, `dt` 1e-12..1e3 s,
  density 1e-6..1e6 kg/m³, viscosity 1e-12..1e3 m²/s. These broad numeric
  envelopes prevent overflow; they do not certify every accepted case.
- Unresolved/non-fitting obstacle geometry: sphere radius below two cells
  or above 20% of a channel dimension; foil chord below sixteen cells or
  above half the x extent; span below eight cells or above 75% of z extent;
  incidence outside ±30 degrees or insufficient wall clearance.

Diagnostics warn when measured Mach exceeds 0.15 or density differs from the
reference by more than 5%. These are warning bits, not permission to describe
the continued flow as validated incompressible flow. Nonfinite macroscopic
fields, density outside 0.2..5 times its reference, or Mach above 0.4 halt the
native handle and reject subsequent stepping/sampling. Checks are made at
batch boundaries; UI batches must remain bounded for responsiveness. There
is no hidden clipping, extra viscosity, time dilation or scripted flow.

An example low-speed air-like mapping is `nu=1.5e-5 m²/s`, `rho=1.2 kg/m³`,
`dx=1 mm`, `dt=2 ms`, `U_center=0.02 m/s`: `nu_L=.03`, `tau_even=.59`, and
reference Mach `.0693`. With 64 y cells, `H=.062 m`, the centerline-based
channel Reynolds number is about 82.7; the fully developed bulk value is
two thirds of that. A 24 mm chord has `Re_chord=32`, and a 12 mm diameter
sphere has `Re_diameter=16`. This is a small viscous-flow demonstration,
not a model of a full-size aircraft at flight speed.

Report both Reynolds-number definition and obstacle resolution. The accepted
minimum geometry sizes only ensure nonempty usable masks. Sixteen chord
cells resolve a 12%-thick foil with roughly two cells across its thickness,
which is not sufficient for accurate lift/drag. Grid refinement, adequate
boundary-layer resolution, and longer domains are still required before
quantitative obstacle-flow claims. No lift/drag coefficients are currently
computed or validated.

## Scenarios and actual boundaries

All cell centers are `((x+.5)*dx,(y+.5)*dx,(z+.5)*dx)`.

- **3D Taylor–Green vortex:** cubic triply periodic box. Initial velocity is
  `U*(sin X*cos Y*cos Z, -cos X*sin Y*cos Z, 0)`, with `X=2*pi*x/L` etc.
  The initial density perturbation is
  `3*U_L^2/16*(cos(2X)+cos(2Y))*(cos(2Z)+2)`, providing its low-Mach
  pressure field. The fully nonlinear three-dimensional solution is not
  the closed-form exponentially decaying two-dimensional vortex.
- **Shear wave:** triply periodic `u_x=U*sin(2*pi*y/Ly)`, `u_y=u_z=0`.
  Its analytic decay is `u_x(y,t)=u_x(y,0)*exp[-nu*(2*pi/Ly)^2*t]`.
- **Plane Poiseuille:** x/z periodic, stationary y walls. Solid y indices are
  0 and `ny-1`; the half-way fluid walls are at physical `y=dx` and
  `y=(ny-1)*dx`. Thus `H=(ny-2)*dx`, and with distance `d=y-dx`, the steady
  reference is `u_x=a_x*d*(H-d)/(2*nu)`. `reference_velocity=0` starts from
  rest; a nonzero value starts from the explicitly specified parabolic
  profile with that centerline velocity. Tests use the Fourier-series
  transient solution before comparing the settled parabola.
- **Sphere duct:** same channel, voxel sphere centered at
  `(0.35*nx*dx,0.5*ny*dx,0.5*nz*dx)`. Periodic copies of the obstacle and
  wake are part of the physical model, not an outflow boundary.
- **Finite-span foil duct:** same center, chord rotated in xy by the
  configured angle, finite span along z. A symmetric 12% thickness
  polynomial is extruded and voxelized. It uses the NACA 0012 thickness
  polynomial with the final coefficient changed from `-.1015` to `-.1036`
  to close the trailing edge. The original polynomial is given in
  [NASA CR-145194](https://ntrs.nasa.gov/api/citations/19770017113/downloads/19770017113.pdf).
  This deliberately modified voxel geometry should not be confused with
  a body-fitted high-resolution NACA benchmark.

Sphere/foil cases initialize the same channel parabola, zero inside solids;
the resulting obstacle adjustment transient is physical evolution of that
initial condition, not a preconverged flow. All solid samples carry zero
velocity. Their numeric mask is 1 for wall, 2 sphere, 3 foil, and zero fluid.
The mask, rather than a smooth decorative object, is the exact resolved
geometry. Curved/tilted walls are stair-stepped half-way links; their local
geometry error is first-order in cell size, unlike aligned plane walls.

## ABI, sampling and resource behavior

`crates/sim-lab/native/aero.h` is the version-one C ABI. Configuration is 112
bytes; diagnostics are 96 bytes. Handles have single-thread ownership.
Exceptions are caught at every fallible C entry point; partially allocated
creation state is cleaned up by RAII. Destruction accepts a null handle.

Preview records are eight FP32 values: xyz meters, uvw meters/second, gauge
pressure Pa, solid mask. For capacity `C>0`, sampling chooses the smallest
integer stride `s` such that `ceil(nx/s)*ceil(ny/s)*ceil(nz/s)<=C` and samples
axis indices `0,s,2s,...`, x fastest. The stride never changes particle/grid
identity within a sampling generation. Capacity zero returns no records.
The native preview ceiling is 1,048,576 records; the public lab API/UI
deliberately imposes a lower 262,144-record ceiling. Full-field readback is a separate
validation/export operation, not part of normal stepping.

Persistent core storage is about 169 bytes per cell: 152 for two population
buffers, 16 for macros and one for geometry, plus small reductions and a
sample buffer. A 128³ lattice is about 338 MiB before preview allocation.
Full readback may grow the reusable sample buffer to another 32 bytes/cell.
CUDA allocations and streams are released with the handle.

## Reproducible numerical and memory checks

From the repository root, with exclusive access to the test GPU:

```sh
nvcc -std=c++17 -O3 -arch=sm_121 -DAERO_SELF_TEST \
  crates/sim-lab/native/aero.cu -o /tmp/galaxy-aero-check
/tmp/galaxy-aero-check
compute-sanitizer --tool memcheck --error-exitcode 99 \
  /tmp/galaxy-aero-check --quick
compute-sanitizer --tool initcheck --error-exitcode 99 \
  /tmp/galaxy-aero-check --quick
compute-sanitizer --tool synccheck --error-exitcode 99 \
  /tmp/galaxy-aero-check --quick
```

`--quick` retains analytic decay, forward/reverse transient and settled
Poiseuille, sampling/batch invariance, nonfinite-state rejection and both
obstacles, while omitting larger refinement/performance cases. It is still
a GPU test. `--bench-only` runs only the warmed 128³ throughput measurement.
Unsupported command-line flags are not a supported interface.

The full executable gates shear-wave refinement at approximately second
order; finest relative L2 error below 0.3%; transient Poiseuille error below
0.5%; settled Poiseuille error below 0.01% at lattice viscosities .05/.1/.2;
mass drift below 1e-5; forced/unforced reversal; and non-mutating diagnostics.
Three-dimensional Taylor–Green kinetic energy must self-converge at matched
physical time under 16³→32³→64³ diffusive refinement. Obstacle tests establish
finite stable evolution, mass conservation and resolved no-slip geometry,
not quantitative drag/lift accuracy.

First DGX Spark measurements (CUDA `sm_121`, FP32, no fast-math):

| Check | Measured result |
| --- | --- |
| Shear relative L2, 16/32/64 cells in y | 0.007101 / 0.001779 / 0.0004245 |
| Settled Poiseuille relative L2, nu_L .05/.1/.2 | 1.18e-6 / 1.46e-5 / 5.65e-6 |
| Forward/reverse shear max velocity discrepancy | 8.38e-9 m/s |
| Largest mass drift in the full reference run | 6.26e-10 |
| 3D vortex energy at .5 s, 16³/32³/64³ | .000437896 / .000453075 / .000456998 J |
| 128³, 128 warmed steps, including final diagnostics | about 1.30 billion cell updates/s |

The throughput number measures stepping and final reductions, not browser
render rate, network transfer, or obstacle convergence time. The fused
kernel uses 71 registers and no local-memory spills in this build. Cache-
resident tiny grids can report a much higher rate and are not used as the
large-grid claim. Raw results are in `output/validation/lab-aero-native.jsonl`;
sanitizer logs use the adjacent `lab-aero-*.txt` names. The existing paused
Galaxy session was left untouched during these isolated checks.
