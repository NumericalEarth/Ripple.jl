# Theory

Ripple is built around the wave-action balance used in phase-averaged
wave-current theory. The core prognostic quantity is the wave action density
``N(\boldsymbol{x}, \boldsymbol{k}, t)``, represented on polar grids as
``N(x, y, \kappa, \phi, t)`` and stored as finite-volume cell averages over
physical cells and spectral control volumes. This page describes both the
continuum equations and the numerical implementation used to approximate
them.
See [Notation](@ref) for the coordinate and symbol conventions used below.

## Action Balance

In canonical wavevector coordinates ``\boldsymbol{k} = (k_x, k_y)``, wave
action is transported by Hamiltonian ray velocities in physical and wavevector
space [BrethertonGarrett1968](@citep), [Whitham1974](@citep). With source
terms, the continuum balance is

```math
\frac{\partial N}{\partial t}
+ \nabla_{\mathbf{x}} \cdot (\dot{\mathbf{x}} N)
+ \nabla_{\mathbf{k}} \cdot (\dot{\mathbf{k}} N)
= S_N ,
```

where

```math
\dot{\mathbf{x}} = \nabla_{\mathbf{k}} \Omega,
\qquad
\dot{\mathbf{k}} = -\nabla_{\mathbf{x}} \Omega.
```

For a smooth Hamiltonian ``\Omega``, the phase-space ray velocity is
divergence-free in the canonical coordinates, so the same equation can be
written in advective form as

```math
\frac{\partial N}{\partial t}
+ \nabla_{\mathbf{k}} \Omega \cdot \nabla_{\mathbf{x}} N
- \nabla_{\mathbf{x}} \Omega \cdot \nabla_{\mathbf{k}} N
= S_N .
```

Ripple stores many spectra in polar cells ``(\kappa, \phi)``. The conservative
equation is still the guiding balance, but polar finite volumes carry the cell
measure ``d^2\boldsymbol{k} = \kappa\, d\kappa\, d\phi``. This is why Ripple's
spectral diagnostics and sources use exact cell measures rather than midpoint
quadrature.

This action balance organizes Ripple's split between physical transport,
spectral refraction, and source tendencies. `horizontal_advection` approximates
the physical flux divergence, `spectral_advection` enables refraction by
currents, and `sources` contributes ``S_N``.

## Wave Action

Ripple's wave action is the action per unit area and per unit density of water.
In terms of the wavenumber spectrum ``\Psi(\boldsymbol{k})`` of the surface
elevation variance, ``\langle \eta^2 \rangle = \int \Psi \, d^2\boldsymbol{k}``,

```math
N = \frac{g \Psi}{\sigma} ,
\qquad \text{so that} \qquad
H_s = 4 \sqrt{\frac{1}{g} \int \sigma N \, d^2\boldsymbol{k}} ,
```

and so that the pseudomomentum ``\boldsymbol{p}`` defined below is the Stokes drift
of the wave field in the limit of weak currents. Diagnostics, initial conditions, and the
source terms `PressureCorrelationInput`,
`MeanSpectrumWhitecapping`, `DepthLimitedBreaking`, and
`DiscreteInteractionApproximation` all use this convention.

## Dispersion And Currents

For finite depth ``d``, the intrinsic surface-gravity-wave frequency is

```math
\sigma^2 = g \kappa \tanh(\kappa d),
```

with deep-water limit ``\sigma^2 = g\kappa``. The absolute frequency used by wave-current
ray theory is

```math
\Omega(\mathbf{x}, \mathbf{k}, t)
= \sigma(\kappa, d) + \mathbf{k} \cdot \mathbf{U}(\mathbf{x}, \kappa, t),
```

where ``\boldsymbol{U}`` is the vertically projected Lagrangian-mean velocity.
This is the Doppler-shifted action transport used in the consistent
wave-current model of [VannesteYoung2026](@citet). Ripple's `InfiniteDepth()`
selects the deep-water dispersion relation, and cannot be combined with `velocities`,
whose Q-transform requires a finite depth.

In finite depth, the intrinsic group velocity magnitude is

```math
c_g
= \frac{1}{2}
  \left( 1 + \frac{2 \kappa d}{\sinh(2 \kappa d)} \right)
  \sqrt{\frac{g \tanh(\kappa d)}{\kappa}} .
```

Ripple precomputes the components of the intrinsic group velocity for each spectral
cell when the model is built, and for each horizontal cell if `depth` varies horizontally.

Differentiating ``\Omega`` with respect to ``\boldsymbol{k}`` gives the velocity that
transports wave action in physical space,

```math
\dot{\boldsymbol{x}} = \nabla_{\boldsymbol{k}} \Omega
= \left ( c_g + \boldsymbol{k} \cdot \frac{\partial \boldsymbol{U}}{\partial \kappa} \right ) \boldsymbol{e}_\kappa
+ \boldsymbol{U} ,
```

which includes a contribution from the dependence of the Doppler velocity on wavenumber.

## Q Projection And Pseudomomentum

The coupling of waves and currents follows the vertical structure emphasized by
[VannesteYoung2026](@citet). For finite depth, Ripple uses the normalized
kernel

```math
Q(z; \kappa, d)
= \frac{2\kappa \cosh(2\kappa[z+d])}{\sinh(2\kappa d)},
\qquad
\int_{-d}^{0} Q(z; \kappa, d)\, dz = 1 .
```

The Doppler velocity for each wavenumber ring is the Q-weighted current

```math
\mathbf{U}(\mathbf{x}, \kappa, t)
= \int_{-d}^{0} Q(z; \kappa, d)\,
  \mathbf{u}^{L}(\mathbf{x}, z, t)\, dz .
```

Ripple computes this integral with finite-volume vertical cell integrals from
CDF differences, so the same discrete Q geometry is used for Doppler velocity,
its κ derivative, and pseudomomentum diagnostics.

Wave pseudomomentum is represented as a Q-projected spectral moment,

```math
\mathbf{p}(\mathbf{x}, z, t)
= \int Q(z; \kappa, d)\,
  \mathbf{k}\, N(\mathbf{x}, \mathbf{k}, t)\, d^2\mathbf{k}.
```

In code, the spectral integral is a finite-volume sum over the model's spectral
cells. `PrescribedVelocities` supplies `uᴸ` externally; `PseudomomentumVelocities`
uses the model action to refresh a self-coupled pseudomomentum velocity before
each tendency evaluation.

## Coupling To The Lagrangian-Mean Flow

In the consistent wave-current model (CWCM) of [VannesteYoung2026](@citet), wave action
``N`` (written ``\mathcal{N}`` by Vanneste and Young) obeys the action balance above with
``\Omega = \sigma + \boldsymbol{k} \cdot \boldsymbol{U}`` (their ``\boldsymbol{\mathcal{U}}``),
and the Lagrangian-mean velocity ``\boldsymbol{u}^L`` obeys the Craik-Leibovich equations
[CraikLeibovich1976](@citep),

```math
\partial_t (\boldsymbol{u}^L - \boldsymbol{p})
+ \left[ \boldsymbol{f} + \nabla \times (\boldsymbol{u}^L - \boldsymbol{p}) \right] \times \boldsymbol{u}^L
+ \nabla \pi = \boldsymbol{u}^{\circ} ,
\qquad
\nabla \cdot \boldsymbol{u}^L = 0 ,
```

with a rigid lid, ``w^L = 0`` at ``z = 0``, and no normal flow through the bottom ``z = -d``.
Here ``\pi`` is a modified pressure, ``\boldsymbol{u}^{\circ}`` is a forcing of the mean flow,
and Vanneste and Young write the pseudomomentum ``\boldsymbol{p}`` in sans-serif. The waves force the flow
through the time derivative of the pseudomomentum and through the vortex force
``-(\nabla \times \boldsymbol{p}) \times \boldsymbol{u}^L``. Equivalently, in a form that exposes
the momentum flux,

```math
\partial_t u^L_i - \partial_t p_i - p_j \partial_i u^L_j
+ \partial_j (u^L_i u^L_j - p_i u^L_j)
+ (\boldsymbol{f} \times \boldsymbol{u}^L)_i + \partial_i \tilde{\pi} = u^{\circ}_i ,
\qquad
\tilde{\pi} = \pi + \boldsymbol{p} \cdot \boldsymbol{u}^L - \tfrac{1}{2} |\boldsymbol{u}^L|^2 .
```

Without forcing (``N^{\circ} = 0`` and ``\boldsymbol{u}^{\circ} = 0``), the coupled system conserves the energy

```math
E = \int \left( \int_{-d}^{0} \tfrac{1}{2} |\boldsymbol{u}^L|^2 \, dz
+ \iint \sigma N \, d^2\boldsymbol{k} \right) d^2\boldsymbol{x} ,
```

the sum of the mean-flow kinetic energy and the intrinsic wave energy (eq. 34 of [VannesteYoung2026](@citet)).
The two parts exchange energy through ``\int \boldsymbol{u}^L \cdot \partial_t \boldsymbol{p} \, dz``,
and forcing of the action, ``N^{\circ}``, supplies energy at the rate ``\iint \Omega N^{\circ} d^2\boldsymbol{k}``,
which includes the Doppler contribution ``\iint \boldsymbol{k} \cdot \boldsymbol{U} N^{\circ} d^2\boldsymbol{k}``.
The Eulerian-mean velocity is ``\boldsymbol{u}^E = \boldsymbol{u}^L - \boldsymbol{p}``,
so ``\boldsymbol{p}`` plays the role of the Stokes drift.

### Mapping onto Ripple

Ripple solves the wave half of the CWCM. The current half is solved by another model, for example
an Oceananigans `HydrostaticFreeSurfaceModel` or `NonhydrostaticModel` whose velocities are ``\boldsymbol{u}^L``:

| CWCM | Ripple |
|:-----|:-------|
| ``N``, ``\partial_t N`` | `model.action`, `time_step!(model, Δt)` |
| ``\boldsymbol{U} = \int Q \boldsymbol{u}^L dz`` | `PrescribedVelocities(u, v)`, refreshed by `update_coupling!(model)` |
| ``\boldsymbol{p} = \iint Q \boldsymbol{k} N d^2\boldsymbol{k}`` | [`pseudomomentum_fields`](@ref) |
| ``\partial_t \boldsymbol{p}`` | [`compute_pseudomomentum_tendency!`](@ref) from ``N`` before and after a step |
| ``\iint \sigma N d^2\boldsymbol{k}`` | [`deep_water_energy_density`](@ref), [`total_deep_water_energy`](@ref) |

`compute_pseudomomentum_tendency!` evaluates ``(\boldsymbol{p}^{+} - \boldsymbol{p}^{-}) / \Delta t`` on the cells of the
current model's grid. For a horizontally uniform flow it is the only wave forcing, and under rotation the
momentum equation reduces to ``\partial_t \boldsymbol{u}^L + f \hat{\boldsymbol{z}} \times \boldsymbol{u}^L = \partial_t \boldsymbol{p}``,
the inertial oscillation of [Hasselmann1970](@citet) that is the subject of the example
"Inertial oscillations driven by growing waves".

For horizontally varying flows, [`CraikLeibovichForcing`](@ref) supplies the complete wave forcing.
With the identity ``(\nabla \times \boldsymbol{u}^L) \times \boldsymbol{u}^L = (\boldsymbol{u}^L \cdot \nabla) \boldsymbol{u}^L - \nabla |\boldsymbol{u}^L|^2 / 2``,
the Craik-Leibovich equation becomes

```math
\partial_t \boldsymbol{u}^L + (\boldsymbol{u}^L \cdot \nabla) \boldsymbol{u}^L + \boldsymbol{f} \times \boldsymbol{u}^L + \nabla \pi'
= \partial_t \boldsymbol{p} + (\nabla \times \boldsymbol{p}) \times \boldsymbol{u}^L ,
```

which is the momentum equation of an Oceananigans `NonhydrostaticModel` (rigid lid, incompressible) whose velocities
are ``\boldsymbol{u}^L``, with the forcing [`momentum_forcing`](@ref) on the right. The ``p_j \partial_i u^L_j`` term of the
flux form is absorbed into the vortex force and the pressure ``\pi'``. [`compute_craik_leibovich_forcing!`](@ref)
evaluates ``\partial_t \boldsymbol{p}`` and the mid-step pseudomomentum ``(\boldsymbol{p}^{+} + \boldsymbol{p}^{-}) / 2`` from
the wave action before and after a wave step. The discretization has two exact discrete properties, which are tested:

- the vortex force does no work: each of its terms is a product of a component of ``\nabla \times \boldsymbol{p}`` and a
  velocity interpolated to the same cell edge, weighted by volume, like an energy-conserving Coriolis scheme;
- the work ``\sum \boldsymbol{u}^L \cdot \partial_t \boldsymbol{p} \, \Delta V`` done on the current equals
  ``\sum \boldsymbol{k} \cdot \boldsymbol{U} \, \partial_t N`` on the wave grid, because ``\boldsymbol{p}`` and ``\boldsymbol{U}``
  use the same Q cell integrals and the interpolation of ``\partial_t \boldsymbol{p}`` to velocity points is the adjoint of the
  interpolation of ``\boldsymbol{u}^L`` to cell centers (on uniform horizontal grids).

The matching change in wave energy, ``\iint \sigma \partial_t N = -\iint \boldsymbol{k} \cdot \boldsymbol{U} \partial_t N``,
follows in the continuum from ``\iint \Omega \{ \Omega, N \} = 0``. Discretely it holds to the order of the scheme:

- with centered physical advection, the work of the group velocity on ``\boldsymbol{k} \cdot \boldsymbol{U}`` sums by parts
  into exactly the centered gradients of ``\boldsymbol{U}`` that refract the waves, so the residual does not depend on
  ``\Delta x`` or ``\Delta \phi``;
- the remaining residual comes from the upwind (WENO) reconstruction of the refraction fluxes in ``\kappa``, and
  converges at fourth order or better in ``\Delta \kappa`` for a smooth spectrum (tested in one tendency evaluation).

Two conditions matter in practice. The wavenumber grid must resolve the spectral peak, since the residual is
several times the exchange when ``\Delta \kappa`` is comparable to the width of the peak. And the wavenumber grid must
*contain* the spectrum: its ends carry no flux, so wave action refracted towards a truncated tail piles up at the
end and changes the wave energy without any exchange with the current, at a rate that does not converge with resolution.
In a swell crossing an eddy (the setup of the example "Two-way coupling of waves and an eddy", run for 30 minutes),
a smooth spectrum that lies inside ``0.02 ≤ \kappa ≤ 0.2`` rad m⁻¹ conserves the coupled energy to 7.3 % of the
exchange with 32² cells, 24 × 24 spectral cells and ``\Delta t = 30`` s, to 0.93 % when all four are refined by a factor of two, and to 0.69 % when they are refined by a factor of four.
The last refinement gains little, which is consistent with a floor set by the action at the lower end of the grid,
about 0.3 % of its peak value, as for the JONSWAP tail below; this floor was not tested separately.
A JONSWAP spectrum with ``T_p = 8`` s truncated at ``\kappa = 0.15`` rad m⁻¹ conserves it only to 10--20 % however
fine the grids, because its ``f^{-5}`` tail is cut where refraction rates, which grow like ``\kappa^2``, still act on
appreciable action. The error is set by the action at the end of the grid, so it decreases as the grid extends:
with 96 cells and ``\Delta t = 30`` s, it is 2.5 % for ``\kappa ≤ 0.4`` and 0.6 % for ``\kappa ≤ 0.8`` rad m⁻¹. Once the grid extends to
``\kappa = 0.8`` with geometric spacing, the error converges with resolution: 3.4 % with 48 cells and 0.10 % with 96.
Two alternatives do not help. Letting action leave through the ends of the grid removes 13--55 % of the exchanged energy
from the waves. Smoothing the jump in the JONSWAP peak width from 0.07 to 0.09 changes the error by less than 1 % of itself.
The splitting of the wave and current steps contributes a first-order error in ``\Delta t`` that is small, about 0.2 % of the exchange with ``\Delta t = 30`` s.

`PseudomomentumVelocities` is a different, diagnostic closure, ``\boldsymbol{u}^L = \boldsymbol{p}``,
in which waves Doppler-shift and refract themselves.

## Refraction

Current gradients bend rays through

```math
\dot{\boldsymbol{k}} = -\nabla_{\boldsymbol{x}} \Omega .
```

In Ripple's polar coordinates this becomes advection in ``\kappa`` and
``\phi``. Let

```math
\boldsymbol{e}_{\kappa} = (\cos\phi, \sin\phi),
\qquad
\boldsymbol{e}_{\phi} = (-\sin\phi, \cos\phi).
```

For the Doppler part ``\boldsymbol{k}\cdot\boldsymbol{U}``, the implemented
current-gradient refraction velocities are

```math
\dot{\kappa}
= -\kappa \,
  \boldsymbol{e}_{\kappa}
  \cdot \nabla_{\boldsymbol{x}}\boldsymbol{U}
  \cdot \boldsymbol{e}_{\kappa},
```

and

```math
\dot{\phi}
= \boldsymbol{e}_{\phi}
  \cdot
  \left[-(\nabla_{\boldsymbol{x}}\boldsymbol{U})^{\mathsf{T}}
  \boldsymbol{e}_{\kappa}\right].
```

In component form, with ``c = \cos\phi`` and ``s = \sin\phi``,

```math
\dot{\kappa}
= -\kappa
\left[
c^2 U_{x,x}
+ cs (U_{y,x} + U_{x,y})
+ s^2 U_{y,y}
\right],
```

and

```math
\dot{\phi}
= cs (U_{x,x} - U_{y,y})
+ s^2 U_{y,x}
- c^2 U_{x,y}.
```

In polar coordinates the conservative form of spectral transport is

```math
\nabla_{\boldsymbol{k}} \cdot (\dot{\boldsymbol{k}} N)
= \frac{1}{\kappa} \frac{\partial}{\partial \kappa} \left ( \kappa \dot{\kappa} N \right )
+ \frac{\partial}{\partial \phi} \left ( \dot{\phi} N \right ) .
```

### Refraction and shoaling by bathymetry

Over variable depth ``d(x, y)``, the intrinsic frequency ``\sigma(\kappa, d)`` varies in space,
and ``\dot{\boldsymbol{k}} = -\nabla_{\boldsymbol{x}} \Omega`` gains the contribution

```math
\dot{\boldsymbol{k}}_d = -\frac{\partial \sigma}{\partial d} \nabla_{\boldsymbol{x}} d ,
\qquad
\frac{\partial \sigma}{\partial d} = \frac{g \kappa^2}{2 \sigma \cosh^2(\kappa d)} = \frac{\kappa \sigma}{\sinh(2 \kappa d)} .
```

In polar coordinates,

```math
\dot{\kappa}_d = -\frac{\partial \sigma}{\partial d} \, \boldsymbol{e}_{\kappa} \cdot \nabla_{\boldsymbol{x}} d ,
\qquad
\dot{\phi}_d = -\frac{1}{\kappa} \frac{\partial \sigma}{\partial d} \, \boldsymbol{e}_{\phi} \cdot \nabla_{\boldsymbol{x}} d ,
```

which are added to the current-gradient velocities above. As waves enter shallower water,
``\dot{\kappa}_d > 0`` and the wavenumber increases at fixed absolute frequency;
``\dot{\phi}_d`` turns rays towards the depth gradient, so that crests align with depth contours.
Over straight, parallel depth contours the component of ``\boldsymbol{k}`` along the contours is
conserved, which is Snell's law, ``\kappa \sin\phi = \text{constant}``. In a steady state the action
flux ``\int c_g N \, d^2 k`` across the contours is conserved, so that the energy of a narrow-banded
swell of fixed frequency varies as ``E \propto 1 / c_g`` and the significant wave height shoals as
``H_s \propto \sqrt{c_{g0} / c_g}``.

The depth gradient is computed once, by centered differences of `depth` at cell centers,
and ``\partial \sigma / \partial d`` is evaluated exactly at the faces of spectral cells.
The same depth determines the dispersion relation, the group velocity, the refraction by bathymetry,
and the Q-transform of the `velocities`. By default it is the depth of the model `grid`,
or of the grid of the `velocities` when the model grid is `Flat` in the vertical;
`depth` may also be an `ImmersedBoundaryGrid` whose bottom defines the bathymetry.
Columns of zero depth, such as the dry columns of an immersed bottom that rises above the surface,
are land: they hold no wave action, and the velocity on faces between land and water is zero, so that
no action flows through the coast. Because the Q-transform needs a finite depth, `InfiniteDepth()`
cannot be combined with `velocities`.

## Source Terms

Operational spectral wave models usually write the right-hand side as a sum of
wind input, nonlinear transfer, whitecapping, bottom friction, depth-limited
breaking, ice or swell dissipation, and optional relaxation terms. Ripple's
source API is deliberately modular: each source returns a local tendency or an
implicit rate, and `SourceTermSet` combines them into `S_N`.

This layout follows the action-balance organization used by third-generation
models such as WAVEWATCH III [WAVEWATCHIII2019](@citep), with source-term
background covered by standard references including [Komen1994](@citep),
[Janssen2004](@citep), and [Holthuijsen2007](@citep). Ripple leaves the choice
of source-term physics explicit in user code.

## Numerical Implementation

Ripple discretizes the action balance with the method of lines and finite volumes
on the product of the horizontal cells of an Oceananigans grid and the cells of a spectral grid.
The unknowns are averages of ``N`` over both the physical cell and the spectral cell, where
the measure of a polar spectral cell, ``\tfrac{1}{2} (\kappa_{m+1/2}^2 - \kappa_{m-1/2}^2) \Delta \phi_n``,
is exact. Spectral integrals, such as the moments in the diagnostics, are sums of cell averages times cell measures.

`model.action` is a [`ProductField`](@ref), indexed with `N[i, j, m, n]`.
Each spectral cell `(m, n)` is a horizontal slab that [`physical_field`](@ref)
wraps in an Oceananigans `Field`.

### Tendencies

One kernel computes the tendency of every cell ``(i, j, m, n)``, as the sum of

1. *Transport in physical space*, ``-\nabla_{\boldsymbol{x}} \cdot (\dot{\boldsymbol{x}} N)``, in flux form with the
   Oceananigans advection scheme `horizontal_advection`. Each spectral cell is advected like a tracer
   with the velocity ``\dot{\boldsymbol{x}}`` interpolated to cell faces. Any Oceananigans scheme and any
   horizontal topology may be used. Boundaries of `Bounded` directions are open: the flux through them
   is upwind, so that waves leave with their interior action and enter with the `boundary_action`
   of the model (zero by default). No action flows into or out of land, where the depth is zero.
2. *Refraction*, in the flux form above, by current gradients when the model has `velocities`, and by
   depth gradients when `depth` varies horizontally, if `spectral_advection = WENO()`.
   Wave action at the faces of spectral cells is reconstructed with fifth-order WENO, and with first-order
   upwinding near the ends of the wavenumber coordinate, through which there is no flux.
   Cell averages are taken with respect to the measure ``\kappa \, \mathrm{d}\kappa = \mathrm{d}(\kappa^2/2)``,
   so the reconstruction in wavenumber uses the coordinate ``\kappa^2 / 2``, which is non-uniform even for
   uniformly-spaced ``\kappa``. The coefficients of the candidate stencils and the optimal weights are tabulated
   for the spacing around each face [Shu1998](@citep), so that the reconstruction is fifth-order on any
   smoothly-stretched grid, such as log-spaced wavenumbers or the wavenumbers of a `FrequencyDirectionGrid`.
3. *Sources*: each source term returns a production and a damping rate, ``S = P - \lambda N``.

Because transport and refraction are in flux form, they conserve the total action exactly.
The tendency kernel is therefore written in terms of face fluxes, which are also used by the positivity limiter.

### Time stepping

`time_step!(model, Δt)` advances the wave action with `:ForwardEuler`, `:AB2` (second-order Adams-Bashforth),
`:RK3` (the third-order strong-stability-preserving Runge-Kutta scheme of Shu and Osher), or
`:SemiImplicitEuler`, which treats the damping rate ``\lambda`` of the sources implicitly.
The clock advances through the stage times, so that time-dependent sources are evaluated at
``t^n`` for the Euler and Adams-Bashforth steppers and at ``t^n``, ``t^n + Δt``, and ``t^n + Δt/2``
for the three stages of `:RK3`.

### Positivity

High-order reconstructions undershoot near sharp gradients, and explicit sinks overshoot when ``Δt λ > 1``,
both of which can make the wave action negative. `:ForwardEuler`, `:SemiImplicitEuler`, and `:RK3`
limit the fluxes and sinks so that the wave action stays nonnegative while transport conserves action exactly.
A first kernel computes the rate ``Q`` at which each cell loses action through the faces that it drains and its
sink, and the fraction ``r = \min(1, N / Δt Q)`` of the outflow that the cell can afford in a forward Euler step.
A second kernel computes the tendency with every flux scaled by the ``r`` of the cell that it drains, which is
the same for both cells that share the face [Zalesak1979](@citet). The limiter leaves positive, smooth solutions
unchanged, and `:RK3` is positivity-preserving because its stages are convex combinations of forward Euler steps.
`:AB2` is conservative but not positivity-preserving.

### Limitations

- Refraction by currents and by variable depth requires a `PolarWaveVectorGrid`.
- The depth is constant in time; there is no refraction by a varying free surface.
- Next to a steep coast, refraction by the large depth gradient may require small time steps.
- The velocities of `PrescribedVelocities` are interpolated to cell centers before the Q-transform,
  and the Doppler velocity is interpolated back to cell faces for transport.

## Garden-Sprinkler-Effect Smoothing

Discrete spectral propagation can create artificial ray-like beams from a
localized source, the Garden Sprinkler Effect (GSE). The issue was analyzed for
discrete spectral wave models by [BooijHolthuijsen1987](@citet) and treated in
WAVEWATCH III with additional smoothing options by [Tolman2002](@citet).

Ripple implements Tolman's spatial-averaging strategy as
`SpatialAveraging(; αs, αn)`. After each full `time_step!`, each spectral bin is
averaged over a small rectangle aligned with the bin's propagation direction:

```math
L_s = \alpha_s |\Delta c_g| \Delta t,
\qquad
L_n = \alpha_n c_g \Delta \phi \Delta t .
```

`L_s` smooths along the propagation direction using neighboring radial group
velocities, while `L_n` smooths across the beam using the directional bin width.
The default `αs = αn = 0.5` matches the discrete-bin extent used for the
idealized estimate in [Tolman2002](@citet). Larger values suppress GSE more
strongly but also smear physically sharp gradients.
