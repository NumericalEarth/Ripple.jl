"""
Ripple.jl is a spectral model for the action of ocean surface waves that is built on Oceananigans.
"""
module Ripple

export
    # Spectral grids
    PolarWaveVectorGrid, CartesianWaveVectorGrid, FrequencyDirectionGrid,
    coordinate_size, coordinate_centers, coordinate_faces, coordinate_spacings,
    k_components, radial_wavenumber,
    spectral_cell_measure, spectral_cell_measures, integrate_spectrum,
    spectral_first_moment_measures, spectral_second_moment_measures,
    spectral_radial_power_measure, spectral_radial_power_average,
    spectral_frequency_power_measure, spectral_frequency_power_average,

    # Fields
    ProductField, WaveActionField, physical_field,

    # Diagnostics
    m0, first_moment, second_moment, mean_square_wavenumber, root_mean_square_wavenumber,
    mean_direction, mean_direction_vector, peak_direction, peak_wavenumber,
    deep_water_peak_phase_speed, wave_age,
    mean_frequency, mean_period, peak_frequency, peak_period,
    surface_elevation_variance, significant_wave_height, total_action,
    deep_water_energy_density, total_deep_water_energy, mean_deep_water_group_speed,

    # Initial conditions
    JONSWAPSpectrum, GaussianWavePacket,

    # Winds
    Clockwise, Counterclockwise, LinearStormTrack,
    StationaryVortexWind, IdealizedHurricaneWind, HollandHurricaneWind,
    wind_velocity, wind_speed, wind_angle,

    # Wave-current coupling
    InfiniteDepth, PrescribedVelocities, PseudomomentumVelocities, WaveCurrentCoupling, update_coupling!,
    QKernel, QTransform, q_value, q_cell_integral, q_cell_integral_κ_derivative,
    compute_doppler_velocity!, compute_doppler_velocity_derivative!,
    compute_pseudomomentum_cell_integrals!, compute_pseudomomentum_cell_averages!,
    compute_pseudomomentum_tendency!, pseudomomentum_fields,
    CraikLeibovichForcing, momentum_forcing, compute_craik_leibovich_forcing!,

    # Source terms
    SourceTermSet, PrecomputedSources, source_tendency, source_split, implicit_source_rate,
    RelaxationToSpectrum,
    LinearWindInput, ExponentialWindInput, PowerLawWindInput, WaveAgeWindInput,
    BulkWindDrag, drag_coefficient, friction_velocity, PressureCorrelationInput, WaveSupportedRoughness,
    WhitecappingDissipation, DepthLimitedBreaking, FrequencyDissipation, WavenumberDissipation,
    BottomFriction, IceDamping, SwellDissipation,
    MeanSpectrumWhitecapping, SourceLimiter, HighFrequencyTail,
    DiscreteInteractionApproximation, SymmetricQuadruplet,

    # Models
    SpectralWaveModel, SpatialAveraging, compute_tendencies!, cfl

using Adapt: Adapt, adapt
using Atomix: @atomic
using KernelAbstractions: @kernel, @index
using OffsetArrays: OffsetArray
using Printf: @sprintf

using Oceananigans: Oceananigans, AbstractModel
using Oceananigans.AbstractOperations: KernelFunctionOperation, @at
using Oceananigans.Advection: WENO, FluxFormAdvection, materialize_advection,
                              _advective_tracer_flux_x, _advective_tracer_flux_y
using Oceananigans.Architectures: Architectures, AbstractArchitecture, CPU, architecture, on_architecture
using Oceananigans.BoundaryConditions: BoundaryConditions, fill_halo_regions!
using Oceananigans.Fields: Fields, AbstractField, Field, CenterField, interior, set!, compute!
using Oceananigans.Grids: Grids, AbstractGrid, RectilinearGrid, Center, Face, Periodic, Bounded, Flat,
                          topology, halo_size, required_halo_size_x, required_halo_size_y,
                          xnode, ynode, znodes, minimum_xspacing, minimum_yspacing,
                          column_depthᶜᶜᵃ
using Oceananigans.OutputWriters: OutputWriters
using Oceananigans.Forcings: Forcing
using Oceananigans.Operators: Δxᶜᶜᶜ, Δyᶜᶜᶜ, Δxᶠᶜᶜ, Δyᶜᶠᶜ, Axᶠᶜᶜ, Ayᶜᶠᶜ, V⁻¹ᶜᶜᶜ,
                              Azᶠᶠᶜ, Vᶠᶜᶜ, Vᶜᶠᶜ, Vᶜᶜᶠ, Vᶠᶠᶜ, Vᶠᶜᶠ, Vᶜᶠᶠ,
                              δxᶠᵃᵃ, δyᵃᶠᵃ, ∂zᶠᶜᶠ, ∂zᶜᶠᶠ, ℑxᶜᵃᵃ, ℑxᶠᵃᵃ, ℑyᵃᶜᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶜ, ℑzᵃᵃᶠ
using Oceananigans.TimeSteppers: TimeSteppers, Clock, tick!, tick_stage!, next_time
using Oceananigans.Utils: launch!, prettytime, time_difference_in_seconds

include("utils.jl")
include("SpectralGrids/SpectralGrids.jl")
include("product_field.jl")
include("Diagnostics/Diagnostics.jl")
include("initial_conditions/jonswap.jl")
include("initial_conditions/gaussian_wave_packet.jl")
include("winds.jl")
include("Coupling/Coupling.jl")
include("Sources/Sources.jl")
include("Models/Models.jl")

end # module
