"""
Type definitions for RAPID2D.jl
"""

# Importing the PlasmaConstants from constants.jl
import RAPID2D: PlasmaConstants


include("diagnostics/types.jl")
include("utils/types.jl")
include("coils/types.jl")


# Abstract types for reaction rate coefficients for a specific species
"""
    AbstractElectronRRCs{T<:AbstractFloat}
"""
abstract type AbstractSpeciesRRCs{FT <: AbstractFloat} end

"""
    InputPaths(; field = "", wall = "")

The input files of a run, each given by its path; an empty entry falls back to the device
lookup under `Input_path`, or to the manual setup for `device_Name = "manual"`.

- `field`: external B and loop voltage, one BREAK file (a static field) or a directory of
  them (a time series). Fallback: `Input_path/<device_Name>/<shot_Name>`.
- `wall`: the wall file (`WALL_NUM N` and N points); `wall_R`/`wall_Z` take precedence.
  Fallback: `Input_path/<device_Name>_First_Wall.dat`, or a box inside the domain.
"""
@kwdef mutable struct InputPaths
    field::String = ""
    wall::String = ""
end

"""
    ManualSetup{FT}(; R = (0.8, 2.4), Z = (-1.2, 1.2), BR = 0.0, BZ = 5.0e-3, Eϕ = 0.3, wall_margin_cells = 3)

The analytic setup used when no field file is given (`device_Name = "manual"` and an empty
`inputs.field`), all its values in one place:

- `R`, `Z`: the domain [m]; `R_min`/`R_max`/`Z_min`/`Z_max` of the config take precedence.
- `BR`, `BZ`: a uniform poloidal field [T]; the toroidal field is `R0B0/R`.
- `Eϕ`: the toroidal electric field at the mean R [V/m], falling as 1/R.
- `wall_margin_cells`: the default box wall sits this many cells inside the domain; it is
  also the wall of a run that is given a field file but no wall.
"""
@kwdef mutable struct ManualSetup{FT <: AbstractFloat}
    R::Tuple{FT, FT} = (0.8, 2.4)
    Z::Tuple{FT, FT} = (-1.2, 1.2)
    BR::FT = 0.0
    BZ::FT = 5.0e-3
    Eϕ::FT = 0.3
    wall_margin_cells::Int = 3
end


"""
    SimulationConfig{FT<:AbstractFloat}

Contains simulation configuration parameters.
"""
@kwdef mutable struct SimulationConfig{FT <: AbstractFloat}
    # Paths
    Input_path::String = "./input"     # Path to input files
    Output_path::String = "./output"   # Path to output files
    Output_prefix::String = ""         # Prefix for output files
    Output_name::String = "RAPID2D"    # Name for output files
    inputs::InputPaths = InputPaths()  # Input files by path (field, wall)

    # Device parameters
    device_Name::String = "manual"     # Device name
    shot_Name::String = "test"         # Shot name
    manual::ManualSetup{FT} = ManualSetup{FT}()  # Analytic setup when no field file is given

    # Grid dimensions
    NR::Int = 50                       # Number of radial grid points
    NZ::Int = 100                      # Number of vertical grid points
    R_min::Union{FT, Nothing} = nothing       # Minimum radial coordinate
    R_max::Union{FT, Nothing} = nothing       # Maximum radial coordinate
    Z_min::Union{FT, Nothing} = nothing       # Minimum vertical coordinate
    Z_max::Union{FT, Nothing} = nothing       # Maximum vertical coordinate

    # Time parameters
    t_start_s::FT = FT(0.0)            # Simulation start time [s]
    t_end_s::FT = FT(1.0e-3)           # Simulation end time [s]
    dt::FT = FT(10.0e-6)                # Time step [s]

    # Physical constants
    constants::PlasmaConstants{FT} = PlasmaConstants{FT}()  # Consolidated physical constants

    # Legacy physical constants (for backward compatibility)
    ee::FT = FT(1.602176634e-19)       # Elementary charge (C)
    me::FT = FT(9.1093837015e-31)      # Electron mass (kg)
    mi::FT = FT(3.34754699166e-27)     # Ion mass (kg)
    eps0::FT = FT(8.8541878128e-12)    # Vacuum permittivity (F/m)
    μ0::FT = FT(1.25663706212e-6)     # Vacuum permeability (H/m)
    kB::FT = FT(1.380649e-23)          # Boltzmann constant (J/K)

    # Field configuration
    R0B0::Union{FT, Nothing} = nothing                 # On-axis R0*B0 value

    # Initial conditions
    prefilled_gas_pressure::Union{FT, Nothing} = nothing  # Prefilled gas pressure (Pa)

    # Limits
    min_Te::FT = FT(0.001)              # Minimum electron temperature (eV)
    max_Te::FT = FT(500.0)             # Maximum electron temperature (eV)

    # Transport parameters
    Dpara0::FT = FT(0.0)               # Base parallel diffusivity: a notional background added to every parallel coefficient [m²/s]
    Dperp0::FT = FT(0.0)               # Base perpendicular diffusivity: a notional background added to D⊥ [m²/s]

    # f_sat, the saturation fraction of the open-line charge sheets' mean field: in a uniform poloidal field the
    # sheets sustain at most the share f_sat of the field that would cancel the driven E∥, whatever the density.
    # In general the ceiling is f_sat E₀ times the policy's factor of the geometry (`flags.mean_sheet_field`), with
    # E₀ the requirement at the in-wall average B_pol; the critical densities read f_sat E₀ under every policy
    # (`update_space_charge_weights!`). The potential is a global solution, and an open line between two points of
    # one wall cannot shield its whole EMF. Tests of the parallel physics alone set 1.
    charge_sheet_saturation_fraction::FT = FT(0.65)

    # Fraction of ions the wall returns to the plasma. 0 = fully absorbing,
    # 1 = perfectly reflecting; the Robin coefficient is ¼v̄_n(1 − R).
    ion_wall_albedo::FT = FT(0.0)
    electron_wall_albedo::FT = FT(0.0)       # fraction of absorbed electrons returned through the same face

    # Output intervals
    snap0D_Δt_s::FT = FT(20.0e-6)  # Time interval for 1D snapshots
    snap2D_Δt_s::FT = FT(100.0e-6)  # Time interval for 2D snapshots
    write_File_Interval_s::FT = FT(1.0e-3)  # Time interval for file writing

    # Wall geometry
    wall_R::Vector{FT} = Vector{FT}()  # Radial coordinates of wall points
    wall_Z::Vector{FT} = Vector{FT}()  # Vertical coordinates of wall points

    # Species: a list such as `(H2[0], H[0], H2[1], H[1])` (`using RAPID2D.Particles: H, H2`),
    # assembled by `initialize!` into `RP.species`; `nothing` for none
    species::Union{Nothing, Tuple} = nothing
    hydrogen::AbstractHydrogenIsotope = Protium()   # the hydrogen isotope of the species
    # How the reaction rates are averaged over the colliding particles, by preference: a process takes its rate
    # from the first closure it has data in, the electron–H₂ collisions among them. `(MaxwellianClosure(),)`
    # runs on a shifted Maxwellian throughout.
    reaction_rate_closures::Tuple = (KineticClosure(), MaxwellianClosure())
    closures::Union{Nothing, Tuple} = nothing      # deprecated name of `reaction_rate_closures`
    processes::Tuple = ()                           # reaction and collision processes beyond the catalog
    rates::Tuple = ()                               # `label => rate model` pairs replacing the catalog's
end

"""
    WallGeometry{FT<:AbstractFloat}

Represents the geometry of the device wall.

Fields:
- `R`: Radial coordinates of wall points
- `Z`: Vertical coordinates of wall points
"""
struct WallGeometry{FT <: AbstractFloat}
    R::Vector{FT}
    Z::Vector{FT}

    function WallGeometry{FT}() where {FT <: AbstractFloat}
        return new{FT}(FT[], FT[])
    end

    # Custom constructor that ensures valid wall geometry
    function WallGeometry{FT}(R::Vector{FT}, Z::Vector{FT}) where {FT <: AbstractFloat}
        @assert length(R) == length(Z) "R and Z must have the same length"
        @assert length(R) >= 3 "At least 3 points needed to define a wall unless creating an empty placeholder"

        new_R, new_Z = copy(R), copy(Z)
        if new_R[1] != new_R[end] || new_Z[1] != new_Z[end]
            push!(new_R, new_R[1])
            push!(new_Z, new_Z[1])
        end
        return new{FT}(new_R, new_Z)
    end
end

function WallGeometry(R::Vector{FT}, Z::Vector{FT}) where {FT <: AbstractFloat}
    return WallGeometry{FT}(R, Z)
end


"""
    ElectronHeatingPowers{FT<:AbstractFloat}

Contains the power terms for electron energy equation.

**Units are W PER ELECTRON, not W/m³.** `update_Te!` applies `(2/3)·P·dt/e` with no
`nₑ` anywhere, matching a `(3/2)d(k_B Tₑ)/dt = ΣP` form in which both sides are the
budget of one electron. Multiply by `nₑ` to get a volumetric power density.

# Fields
- `tot`: Total, the sum the temperature update consumes
- `drag`: Ordered drift converted to random motion (neutral friction + Coulomb)
- `ela`: Lost to neutrals via elastic recoil, ~2mₑ/M per momentum-transfer collision
- `conv`: From convective transport
- `diffu`: From diffusive transport
- `heat`: From heating sources (e.g., ohmic)
- `iz`: Lost to ionization
- `exc`: Lost to excitation
- `diss_exc`: Lost to dissociative excitation (DISS group)
- `diss_iz`: Lost to dissociative ionization (35 eV/event)
- `dilution`: Redistribution when newborn electrons enter at rest; not a loss of total
  electron energy
- `equi`: Given to the ions by Coulomb collisions, the step's mean (`ei_exchange_energy!`);
  applied on its own, not in `tot`
- `visc_heat`: the viscous heating of u∥ per electron, `mₑ Γ_M(u∥)` = −Π:∇u / nₑ with Π = −mₑ nₑ D ∇u∥; the
  kinetic energy of the parallel flow the diffusion erases (`viscous_heating!`)
"""
@kwdef mutable struct ElectronHeatingPowers{FT <: AbstractFloat}
    dims::Tuple{Int, Int}  # Grid dimensions (NR, NZ)

    # Power terms - all in W PER ELECTRON (see the docstring), not W/m³
    tot::Matrix{FT} = zeros(FT, dims)        # Total
    drag::Matrix{FT} = zeros(FT, dims)       # Power from drag forces
    ela::Matrix{FT} = zeros(FT, dims)        # Power lost to neutrals via elastic collisions
    conv::Matrix{FT} = zeros(FT, dims)       # Power from convective transport
    diffu::Matrix{FT} = zeros(FT, dims)      # Power from diffusive transport
    heat::Matrix{FT} = zeros(FT, dims)       # Power from heating (q)
    iz::Matrix{FT} = zeros(FT, dims)         # Power from ionization
    exc::Matrix{FT} = zeros(FT, dims)        # Power from excitation
    diss_exc::Matrix{FT} = zeros(FT, dims)   # Power lost to dissociative excitation (DISS group)
    diss_iz::Matrix{FT} = zeros(FT, dims)    # Power lost to dissociative ionization (35 eV/event)
    dilution::Matrix{FT} = zeros(FT, dims)   # Power from density dilution
    equi::Matrix{FT} = zeros(FT, dims)       # Given to the ions over the step, not in tot
    # The mixing's own heating: mₑ Γ_M(u∥), the kinetic energy of the parallel flow that the
    # exchange of momentum between parcels erased (electron-diffusive-transport.md §4)
    visc_heat::Matrix{FT} = zeros(FT, dims)
end

# Constructor with dimensions
function ElectronHeatingPowers{FT}(dimensions::Tuple{Int, Int}) where {FT <: AbstractFloat}
    return ElectronHeatingPowers{FT}(dims = dimensions)
end
function ElectronHeatingPowers{FT}(NR::Int, NZ::Int) where {FT <: AbstractFloat}
    return ElectronHeatingPowers{FT}(dims = (NR, NZ))
end

"""
    ElectronRateJacobians{FT}

`∂ν/∂Tₑ` [1/(s·eV)] for four of `PlasmaState`'s `ν_en_*` frequencies (`iz`,
`mom_tot`, `mom_ela`, `diss_iz`; `ν_en_iz_tot` is derived downstream, not
differentiated here), plus `∂P/∂Tₑ` [W per electron / eV] for the three
energy-ledger sinks (`ela_erg`, `exc_erg`, `diss_exc_erg`) — the table half of
`∂P/∂Tₑ`.

Written by [`update_RRCs!`](@ref) alongside the frequencies themselves, at the
same evaluation point, and only under `scheme.atomic == ExpRB` **and**
`exprb_eigenvalue == FullLinearResponse` — the one policy that reads them. `fresh`
records whether the last rate step was that policy, because both flags stay mutable
after `initialize!`: switching depth mid-run would otherwise hand
`_eig_Te_from_linear_response!` surfaces that are zero, or evaluated at a state one
or more steps old. It refuses instead.

Each is `n_H2_gas · (3/2) · ∂K/∂Ē`. The `3/2` is `∂Ē/∂Tₑ` for
`Ē = 3/2·Tₑ + ½mₑu∥²/e` at fixed `u` — constant, which is what keeps the chain
rule to one scalar multiply and lets `RRC_EoverP_Erg.dK_dĒ` stand in directly.

Evaluated at the step-entry state `(Tₑⁿ, uⁿ)`, like the frequencies: both come
from the `update_RRCs!` at the end of the previous iteration. Not at `u^{n+1}`,
despite the sequential split putting `update_ue_para!` first. Harmless — the
fixed point of the energy equation does not depend on the Jacobian at all — but
it is a lag, and a term that pretends otherwise will drift.
"""
@kwdef mutable struct ElectronRateJacobians{FT <: AbstractFloat}
    dims::Tuple{Int, Int}

    iz::Matrix{FT} = zeros(FT, dims)        # ∂ν_en_iz/∂Tₑ
    mom_tot::Matrix{FT} = zeros(FT, dims)   # ∂ν_en_mom_tot/∂Tₑ
    # ∂ν_en_mom_ela/∂Tₑ. Diagnostic-only, twin of `ν_en_mom_ela` itself: nothing in
    # src/ reads it (no solver term uses ν_en_mom_ela), but it is materialized and
    # tested for the same reason that frequency is — it must stay consistent with
    # the K_mom_by_* closure it audits.
    mom_ela::Matrix{FT} = zeros(FT, dims)
    diss_iz::Matrix{FT} = zeros(FT, dims)       # ∂ν_en_diss_iz/∂Tₑ
    # Derivatives of the RAW ledger products `P_en_* = n_gas·Kerg_*`, via ∂Kerg/∂Ē. The
    # cold-target factor is NOT inside them: `ela_erg` and `exc_erg` are combined with it
    # by the product rule during eigenvalue assembly (`dν.X_erg·cold + P_en_X·dcold`),
    # which is why they must stay factor-free here.
    ela_erg::Matrix{FT} = zeros(FT, dims)       # ∂P_en_ela/∂Tₑ, no cold-target factor
    exc_erg::Matrix{FT} = zeros(FT, dims)       # ∂P_en_exc/∂Tₑ, no cold-target factor
    diss_exc_erg::Matrix{FT} = zeros(FT, dims)  # ∂P_en_diss_exc/∂Tₑ (consumed raw anyway)

    # Did the last update_RRCs! materialize the fields above? Never true before the
    # first rate step, which is exactly right: they are zeros then.
    fresh::Bool = false
end

function ElectronRateJacobians{FT}(dimensions::Tuple{Int, Int}) where {FT <: AbstractFloat}
    return ElectronRateJacobians{FT}(dims = dimensions)
end

"""
    ExpRBTerms{FT<:AbstractFloat}

What [`exprb_bern`](@ref) is evaluated at, per family. A namespace because `z` and `λ`
are already taken here — `z` is the vertical coordinate and the charge state, `λ` a
mean free path and the Coulomb logarithm.

# Fields
- `eig_Te`, `eig_Ti` — `(2/3e)·∂P/∂T` [1/s], signed. Written by
  `update_electron_power_jacobian!` / `update_ion_power_jacobian!` under
  `scheme.atomic == ExpRB`; `z = eig·Δt` is formed where it is used.
- `z_growth` — `cap(ν_en_iz_tot·Δt)`, **the exponent the last continuity solve
  used**, cap included. `reaction_θ` and `update_reaction_counts!` must weight
  the ledger with this and not `Δt·ν_en_iz_tot`, which is larger whenever the
  cap bound.
- `growth_fitted` — whether that solve was the ExpRB one, so the weight is read off
  the solve rather than off a flag that may have moved since.

Only what a *second* consumer needs is stored; `atomic` keeps its exponent local.
Named for the family because a second growth channel sums into the same diagonal.
"""
@kwdef mutable struct ExpRBTerms{FT <: AbstractFloat}
    dims::Tuple{Int, Int}

    eig_Te::Matrix{FT} = zeros(FT, dims)
    eig_Ti::Matrix{FT} = zeros(FT, dims)
    z_growth::Matrix{FT} = zeros(FT, dims)

    # Did the solve that wrote `z_growth` run under ExpRB? `reaction_θ` answers for
    # that solve, and `scheme.growth` can move between the two calls.
    growth_fitted::Bool = false
end

function ExpRBTerms{FT}(dimensions::Tuple{Int, Int}) where {FT <: AbstractFloat}
    return ExpRBTerms{FT}(dims = dimensions)
end

"""
    IonHeatingPowers{FT<:AbstractFloat}

Contains the power terms for ion energy equation.

**Units are W PER ION, not W/m³** — the same convention as [`ElectronHeatingPowers`].
`update_Ti!` applies `(2/3)·P·dt/e` with no `nᵢ` anywhere. Multiply by `nᵢ` for a
volumetric power density.

# Fields
- `tot`: Total, the sum the temperature update consumes
- `atomic`: From atomic processes
- `conv`: Convection and compression of Tᵢ, by the velocity that moved the densities
- `diffu`: The diffusive carriage and conduction of Tᵢ (`ion_heat_carriage`)
- `visc_heat`: the viscous heating of u_i∥ per ion, `m̄ᵢ Γ_M(u_i∥)` (`ion_momentum_carriage`)
- `equi`: Taken from the electrons by Coulomb collisions, the step's mean
  (`ei_exchange_energy!`); applied on its own, not in `tot`
"""
@kwdef mutable struct IonHeatingPowers{FT <: AbstractFloat}
    dims::Tuple{Int, Int}  # Grid dimensions (NR, NZ)

    # Power terms - all in W PER ION (see the docstring), not W/m³
    tot::Matrix{FT} = zeros(FT, dims)        # Total
    atomic::Matrix{FT} = zeros(FT, dims)     # Power from atomic processes
    conv::Matrix{FT} = zeros(FT, dims)       # Convection and compression
    diffu::Matrix{FT} = zeros(FT, dims)      # Diffusive carriage and conduction
    visc_heat::Matrix{FT} = zeros(FT, dims)  # Viscous heating of u_i∥
    equi::Matrix{FT} = zeros(FT, dims)       # Taken from the electrons over the step, not in tot
end

# Constructor with dimensions
function IonHeatingPowers{FT}(dimensions::Tuple{Int, Int}) where {FT <: AbstractFloat}
    return IonHeatingPowers{FT}(dims = dimensions)
end
function IonHeatingPowers{FT}(NR::Int, NZ::Int) where {FT <: AbstractFloat}
    return IonHeatingPowers{FT}(dims = (NR, NZ))
end

"""
    PlasmaState{FT<:AbstractFloat}
Contains the plasma state variables including density, temperature, and velocity components.
"""
@kwdef mutable struct PlasmaState{FT <: AbstractFloat}
    # Dimensions
    dims::Tuple{Int, Int} # (NR, NZ)

    # Gas temperature (scalar)
    T_gas_eV::FT = FT(0.026)           # Gas temperature [eV]

    # Densities
    ne::Matrix{FT} = zeros(FT, dims)    # Electron density [m^-3]
    # The species store [m⁻³] (`build_species_store!`): each ion parent's charge states z = 1…Z
    # as `n_ions[k][:, :, z]`, each parent's neutral gas as `n_gas[j]`. Two of its entries go by
    # their old names, computed and written in place: `ni`, the ion the transport moves first
    # (H₂⁺ by default, not a total over species: that is `ni_tot`), in the slot `ni_slot`, and
    # `n_H2_gas`, the H₂ gas, `n_gas[h2_slot]`
    n_ions::Vector{Array{FT, 3}} = [zeros(FT, dims..., 1)]
    n_gas::Vector{Matrix{FT}} = [zeros(FT, dims)]
    ni_slot::Tuple{Int, Int} = (1, 1)
    h2_slot::Int = 1
    store_generation::Int = 0           # how many layouts the store has had: a new one changes it

    # Temperatures
    Te_eV::Matrix{FT} = zeros(FT, dims) # Electron temperature [eV]
    Ti_eV::Matrix{FT} = zeros(FT, dims) # Ion temperature [eV]

    # Velocities - parallel components
    ue_para::Matrix{FT} = zeros(FT, dims)  # Electron parallel velocity [m/s]
    ui_para::Matrix{FT} = zeros(FT, dims)  # Ion parallel velocity [m/s]

    # Velocities - vector components
    ueR::Matrix{FT} = zeros(FT, dims)   # Electron R velocity [m/s]
    ueZ::Matrix{FT} = zeros(FT, dims)   # Electron Z velocity [m/s]
    ueϕ::Matrix{FT} = zeros(FT, dims)   # Electron ϕ velocity [m/s]
    uiR::Matrix{FT} = zeros(FT, dims)   # Ion R velocity [m/s]
    uiZ::Matrix{FT} = zeros(FT, dims)   # Ion Z velocity [m/s]
    uiϕ::Matrix{FT} = zeros(FT, dims)   # Ion ϕ velocity [m/s]

    # perpendicular velocity induced by MHD force (JxB)
    uMHD_R::Matrix{FT} = zeros(FT, dims)
    uMHD_Z::Matrix{FT} = zeros(FT, dims)

    # mean ExB transport
    mean_ExB_R::Matrix{FT} = zeros(FT, dims) # Mean ExB drift R component [m/s]
    mean_ExB_Z::Matrix{FT} = zeros(FT, dims) # Mean ExB drift Z component [m/s]

    # Global JxB force balance accelerations
    mean_aR_by_JxB::Matrix{FT} = zeros(FT, dims) # Mean JxB acceleration R component [m/s²]
    mean_aZ_by_JxB::Matrix{FT} = zeros(FT, dims) # Mean JxB acceleration Z component [m/s²]

    # The space charge's regime (`update_space_charge_weights!`)
    nc_para::Matrix{FT} = zeros(FT, dims) # density at which the charge sheets' Debye field cancels the driven E∥ [m^-3]
    nc_perp::Matrix{FT} = zeros(FT, dims) # density at which their E×B drift outruns the parallel streaming in RZ [m^-3]
    # how much of what the code does not resolve a closure carries
    turbulence_weight::Matrix{FT} = zeros(FT, dims) # w_turb: the turbulent E×B mixing's onset, min(1, √(n/nc_perp))
    ambipolar_weight::Matrix{FT} = zeros(FT, dims)  # w_amb ∈ [0, 1]: the ambipolar coupling, 1 on closed lines, min(1, √(n/nc_para)) on open ones

    # Collision parameters
    lnΛ::Matrix{FT} = zeros(FT, dims)   # ELECTRON-ion Coulomb logarithm (NRL p.34b)
    # Ion-ion Coulomb logarithm (NRL p.34c). Separate from `lnΛ` because the two
    # differ by the temperature they carry inside the log: with Te ≫ Ti the
    # electron form overstates ν_ii by tens of percent, and ν_ii is what every
    # per-species ion diffusivity is scaled from.
    lnΛ_ii::Matrix{FT} = zeros(FT, dims)
    ν_ei::Matrix{FT} = zeros(FT, dims) # Electron-ion collision frequency [1/s]
    ν_ii::Matrix{FT} = zeros(FT, dims) # ion-ion collision frequency [1/s]
    sptz_fac::Matrix{FT} = zeros(FT, dims) # Spitzer factor for conductivity
    ν_ei_eff::Matrix{FT} = zeros(FT, dims) # Effective electron-ion collision frequency [1/s]
    # Electron-neutral reaction frequencies, ν = n_H2_gas · K(E/p, Ē).
    # Written by `update_RRCs!` and by nothing else, at exactly one point per step, so
    # every consumer within a step sees the same evaluation state. Read them; do not
    # re-query the RRC tables (see internal/docs/src/notes/design/rrc-single-evaluation-point.md).
    # The H₂ → H₂⁺ channel ALONE. Dissociative ionization is `ν_en_diss_iz`, and anything
    # that wants "an electron was made" wants `ν_en_iz_tot` below — not this.
    ν_en_iz::Matrix{FT} = zeros(FT, dims) # Non-dissociative ionization rate [1/s]
    ν_en_mom_tot::Matrix{FT} = zeros(FT, dims) # Electron drift-friction frequency (v_z-weighted) [1/s]
    # Diagnostic-only, and the sole auditor of the K_mom_by_* momentum-ledger closure.
    # NOT a solver input: the elastic energy sink is P_en_ela, not this frequency.
    ν_en_mom_ela::Matrix{FT} = zeros(FT, dims) # Elastic share of the drift friction [1/s]
    ν_en_diss_iz::Matrix{FT} = zeros(FT, dims) # Dissociative-ionization rate [1/s]
    # ELECTRON production: both channels make exactly one electron per event, so this is
    # what continuity, dilution and the growth exponent take. Under the INTERIM(diz-ion-species)
    # (`REACTION_STOICHIOMETRY.diz`, until H⁺ is a transportable species) it is also what
    # every ION-side rate takes: DI's ion is booked to H₂⁺ too, so H₂⁺ now comes from both
    # channels, not from `ν_en_iz` alone. That will change back to `ν_en_iz` (with H⁺
    # gaining its own rate) when multi-species ion transport lands.
    ν_en_iz_tot::Matrix{FT} = zeros(FT, dims) # ν_en_iz + ν_en_diss_iz [1/s]
    # Energy-ledger sinks, P = n_H2_gas · Kerg [W per electron]. Written by the same
    # `update_RRCs!` at the same evaluation point as the frequencies above.
    # `P_en_ela` is the RAW cold-target coefficient: it does NOT vanish at Tₑ = T_gas.
    # The `(1 − 3T_gas/2Ē)` factor is applied at the use site, not here, so this array
    # stays a pure function of the table.
    P_en_ela::Matrix{FT} = zeros(FT, dims)      # elastic recoil [W]
    P_en_exc::Matrix{FT} = zeros(FT, dims)      # EXC group: singlets + vib + rot [W]
    P_en_diss_exc::Matrix{FT} = zeros(FT, dims) # DISS group: triplets [W]
    # ∂ν/∂Tₑ for four of the frequencies above, plus ∂P/∂Tₑ for the three
    # energy-ledger sinks above (seven fields total) — see `ElectronRateJacobians`.
    # Written by the same `update_RRCs!` at the same evaluation point — and only
    # when `flags.scheme.atomic == ExpRB`.
    dν_dTe::ElectronRateJacobians{FT} = ElectronRateJacobians{FT}(dims)
    # What `B` is evaluated at, per family. Written only where the matching
    # `flags.scheme.<family>` is `ExpRB`; see [`ExpRBTerms`](@ref).
    exprb::ExpRBTerms{FT} = ExpRBTerms{FT}(dims)

    Rue_ei::Matrix{FT} = zeros(FT, dims) # ue change rate by electron-ion collision
    # The momentum the electrons took from the ions over the step, per volume [kg m⁻² s⁻¹]:
    # Δt mₑ nₑ Rue_ei at the density the electron momentum equation saw (before continuity).
    # The ions take −I_ei (`update_ui_para!`), so the exchange cancels exactly.
    I_ei::Matrix{FT} = zeros(FT, dims)
    # The heat of that friction over the step, per electron [W]: the kinetic energy it took from the
    # relative drift, −I_ei (ū_e − u_i)/(nₑ Δt) with ū_e the step's mean u∥ (`record_ei_impulse!`)
    ei_friction_heat::Matrix{FT} = zeros(FT, dims)
    # The energy the electrons gave the ions by Coulomb collisions over the step, per volume
    # [J/m³] (`ei_exchange_energy!`): the ions take +, the electrons −.
    ei_exchange_energy::Matrix{FT} = zeros(FT, dims)

    # The ion species summed node by node (`update_charge_states!`): Σ nₛ, Σ zₛ nₛ (the
    # charge the current and quasineutrality see), Σ zₛ² nₛ (what electrons scatter on),
    # Σ mₛ nₛ [kg/m³], the mean ion mass Σ (nₛ/Σn) mₛ [kg] and the composition
    # Zeff = Σ zₛ² nₛ / Σ zₛ nₛ (Spitzer). Where there are no ions the means are the first
    # species' values; with one species every one is that species' density times 1, z, z², m,
    # its mass and its charge.
    ni_tot::Matrix{FT} = zeros(FT, dims)
    Zni_tot::Matrix{FT} = zeros(FT, dims)
    Z2ni_tot::Matrix{FT} = zeros(FT, dims)
    mni_tot::Matrix{FT} = zeros(FT, dims)
    mi_mean::Matrix{FT} = zeros(FT, dims)
    Zeff::Matrix{FT} = ones(FT, dims)
    # Current densities
    Jϕ::Matrix{FT} = zeros(FT, dims)    # Toroidal current density [A/m²]

    # Power sources/sinks - using new struct-based approach
    ePowers::ElectronHeatingPowers{FT} = ElectronHeatingPowers{FT}(dims)
    iPowers::IonHeatingPowers{FT} = IonHeatingPowers{FT}(dims)
end

function PlasmaState{FT}(dimensions::Tuple{Int, Int}) where {FT <: AbstractFloat}
    return PlasmaState{FT}(dims = dimensions)
end
function PlasmaState{FT}(NR::Int, NZ::Int; kwargs...) where {FT <: AbstractFloat}
    return PlasmaState{FT}(dims = (NR, NZ); kwargs...)
end

# `ni` and `n_H2_gas` are entries of the species store, read where they lie: the plane of the bulk
# ion and the H₂ gas matrix
@inline function Base.getproperty(pla::PlasmaState, name::Symbol)
    name === :ni && return ion_plane(pla, getfield(pla, :ni_slot))
    name === :n_H2_gas && return getfield(pla, :n_gas)[getfield(pla, :h2_slot)]
    return getfield(pla, name)
end

Base.propertynames(pla::PlasmaState, ::Bool = false) = (fieldnames(typeof(pla))..., :ni, :n_H2_gas)

"The density plane of the stored ion in slot `(k, z)`: parent k in charge state z."
ion_plane(pla::PlasmaState, (k, z)::Tuple{Int, Int}) = view(getfield(pla, :n_ions)[k], :, :, z)

# The species store is written in place (`.=`) and laid out only by `build_species_store!` (the
# step transaction copies a store of the same layout back, its slots included): a rebound entry
# would leave the solvers reading the arrays it replaced
const SPECIES_STORE_FIELDS = (:ni, :n_H2_gas, :n_ions, :n_gas, :ni_slot, :h2_slot, :store_generation)

function Base.setproperty!(pla::PlasmaState, name::Symbol, x)
    name in SPECIES_STORE_FIELDS && throw(
        ArgumentError("plasma.$name belongs to the species store: write into it (`.=`) instead of rebinding it")
    )
    return setfield!(pla, name, convert(fieldtype(typeof(pla), name), x))
end


"""
    Fields{FT<:AbstractFloat}

Contains the electromagnetic field variables.

Fields include components of the magnetic and electric fields.
"""
@kwdef mutable struct Fields{FT <: AbstractFloat}
    # Dimensions
    dims::Tuple{Int, Int} # (NR, NZ)

    # R0B0
    R0B0::FT = FT(0.0)

    # The prescribed field: laid down as input (field files or the manual setup), not solved
    BR_presc::Matrix{FT} = zeros(FT, dims)        # [T]
    BZ_presc::Matrix{FT} = zeros(FT, dims)        # [T]
    LV_presc::Matrix{FT} = zeros(FT, dims)        # loop voltage [V]
    ψ_presc::Matrix{FT} = zeros(FT, dims)         # [Wb/rad]
    Eϕ_presc::Matrix{FT} = zeros(FT, dims)        # [V/m]
    Eϕ_para_presc::Matrix{FT} = zeros(FT, dims)    # Eϕ_presc bϕ [V/m]

    # The vertical-field control's vacuum field (`IdealVerticalFieldControl`), added to the total
    # only when the run has one
    BR_ctrl::Matrix{FT} = zeros(FT, dims)       # [T]
    BZ_ctrl::Matrix{FT} = zeros(FT, dims)       # [T]
    ψ_ctrl::Matrix{FT} = zeros(FT, dims)        # [Wb/rad]
    Eϕ_ctrl::Matrix{FT} = zeros(FT, dims)       # induced by ψ_ctrl's change over the step [V/m]
    Eϕ_para_ctrl::Matrix{FT} = zeros(FT, dims)   # Eϕ_ctrl bϕ [V/m]

    # The fields of the currents RAPID2D solves for, coils (walls included) and plasma together: the
    # state the coupled solve carries. Each source alone is computed on demand (plasma_flux_on_grid,
    # coil_flux_on_grid) and written to the 2D snapshots.
    BR_coils_pla::Matrix{FT} = zeros(FT, dims)       # [T]
    BZ_coils_pla::Matrix{FT} = zeros(FT, dims)       # [T]
    ψ_coils_pla::Matrix{FT} = zeros(FT, dims)        # [Wb/rad]
    Eϕ_coils_pla::Matrix{FT} = zeros(FT, dims)       # induced by ψ_coils_pla's change over the step; below the Ampère gate, the coils' alone [V/m]
    Eϕ_coils_pla_prev::Matrix{FT} = zeros(FT, dims)  # the same, one step before [V/m]
    # The open-line charge sheets' field by component: "pol" along b̂_pol (the poloidal direction), "rad" along the
    # flux-normal ∇ψ/|∇ψ| = φ̂ × b̂_pol (across the lines). E_pol projects onto E∥ and drifts across the lines; E_rad drifts along them.
    Epol_mean::Matrix{FT} = zeros(FT, dims)         # Ē_pol, the mean poloidal component (E∥ cancellation, mean E×B across the lines): magnitude, the sign is set where it is applied [V/m]
    Erad_fluc::Matrix{FT} = zeros(FT, dims)         # δE_r, the fluctuating flux-normal component (turbulent E×B mixing along b̂_pol): effective amplitude, min(∫min(|E∥|B/B_pol, E_Debye)dl_pol/L_pol, E_Debye) [V/m]
    Epol_para_pla::Matrix{FT} = zeros(FT, dims)     # the signed parallel projection of the sheets' mean poloidal field, against the driven E∥ [V/m]
    Eϕ_para_coils_pla::Matrix{FT} = zeros(FT, dims)  # Eϕ_coils_pla bϕ [V/m]

    # Total fields: prescribed + coils and plasma (+ vertical-field control)
    BR::Matrix{FT} = zeros(FT, dims)            # Total radial magnetic field [T]
    BZ::Matrix{FT} = zeros(FT, dims)            # Total vertical magnetic field [T]
    Bϕ::Matrix{FT} = zeros(FT, dims)            # Toroidal magnetic field [T]

    # Derived field quantities
    Bpol::Matrix{FT} = zeros(FT, dims)          # Poloidal magnetic field [T]
    Btot::Matrix{FT} = zeros(FT, dims)          # Total magnetic field [T]

    # Magnetic field unit vectors
    bR::Matrix{FT} = zeros(FT, dims)            # Radial unit vector
    bZ::Matrix{FT} = zeros(FT, dims)            # Vertical unit vector
    bϕ::Matrix{FT} = zeros(FT, dims)            # Toroidal unit vector

    bpol_R::Matrix{FT} = zeros(FT, dims)        # R component of b̂_pol, the poloidal unit vector (0 at a poloidal null)
    bpol_Z::Matrix{FT} = zeros(FT, dims)        # Z component of b̂_pol

    # Electric field components
    ER::Matrix{FT} = zeros(FT, dims)            # Radial electric field [V/m]
    EZ::Matrix{FT} = zeros(FT, dims)            # Vertical electric field [V/m]
    Eϕ::Matrix{FT} = zeros(FT, dims)            # Toroidal electric field [V/m]

    # Parallel electric field
    E_para_tot::Matrix{FT} = zeros(FT, dims)    # Total parallel electric field [V/m]

    # Magnetic flux
    ψ::Matrix{FT} = zeros(FT, dims)             # Total magnetic flux [Wb/rad]
end

# Constructor with separate dimensions
function Fields{FT}(dimensions::Tuple{Int, Int}) where {FT <: AbstractFloat}
    return Fields{FT}(dims = dimensions)
end
function Fields{FT}(NR::Int, NZ::Int) where {FT <: AbstractFloat}
    return Fields{FT}(dims = (NR, NZ))
end

"""
    WallFace{FT}

One outward face of an in-wall cell — the interface across which that cell
exchanges particles with the wall.

- `rid`, `zid`, `nid`  the **in-wall** cell that owns the face (grid indices and
  linear index). A face always belongs to the cell on the plasma side.
- `outward`  index step `(ΔR, ΔZ)` from that cell across the face, one of
  `(±1, 0)` or `(0, ±1)`. The cell it points at is on or outside the wall, and
  may be off-grid entirely when the wall coincides with the grid frame.
- `area`  `A_f` [m²], the true area of the surface of revolution.
- `area_per_volume`  `A_f/V_i` [1/m], the factor a boundary flux is multiplied by
  to become a rate in the owning cell: `∂n_i/∂t = −(A_f/V_i)·Γ_f`.

Both `area` and `area_per_volume` are stored because they answer different
questions. `area` converts a flux density into particles per second (a
diagnostic, and the wall ledger); `area_per_volume` is the coefficient a Robin
condition subtracts from the diagonal. Deriving one from the other at each call
site is how they drift apart, and they must not — absorption and re-emission are
only exactly reciprocal across a face if both use the same pair.
"""
struct WallFace{FT <: AbstractFloat}
    rid::Int
    zid::Int
    nid::Int
    outward::Tuple{Int, Int}
    area::FT
    area_per_volume::FT
end

"""
    Transport{FT<:AbstractFloat}

Contains the transport coefficients for the plasma.

Fields include diffusion coefficients in different directions.
"""
@kwdef mutable struct Transport{FT <: AbstractFloat}
    # Dimensions
    dims::Tuple{Int, Int} # (NR, NZ)

    # Base diffusivity values
    Dpara0::FT = FT(1.0)            # Base parallel diffusion coefficient [m²/s]
    Dperp0::FT = FT(0.1)            # Base perpendicular diffusion coefficient [m²/s]

    # Parallel diffusion coefficients
    Dpara_e_coll::Matrix{FT} = zeros(FT, dims)  # Electron parallel diffusion coefficient due to collisions [m²/s]
    Dpara_i_coll::Matrix{FT} = zeros(FT, dims)  # the bulk ions' on the gas and their births, Tᵢ/(mᵢ(ν_in + ν_birth)) [m²/s]
    ν_amb::Matrix{FT} = zeros(FT, dims)  # the ambipolar pair's drag rate per ion mass, (Z̄mₑν_en' + m̄ᵢ(ν_in + ν_birth))/m̄ᵢ [1/s]
    Dpara_amb::Matrix{FT} = zeros(FT, dims)  # ambipolar, both species alike: c_s²/ν_amb under the sound speed's ceilings [m²/s]
    u_para_amb_gradT::Matrix{FT} = zeros(FT, dims)  # the ambipolar temperature-gradient drift along b̂, −w D_amb ∇∥ln(Z̄Tₑ+Tᵢ): the thermodiffusion part of the pair's pressure flux, both species alike [m/s]
    νi_eff::Matrix{FT} = zeros(FT, dims)  # Ion momentum-randomizing collision frequency [1/s]
    # Kept apart because they scale differently with the ion's charge: the Coulomb
    # half carries Z², a charge-exchange or elastic hit on H₂ does not.
    νi_neutral::Matrix{FT} = zeros(FT, dims)  # ion-neutral part of νi_eff [1/s]
    νi_birth::Matrix{FT} = zeros(FT, dims)    # the ions born at rest from the gas, a drag on the ion fluid: (m_born/m̄ᵢ) Z̄ ν_iz [1/s]
    νi_coulomb::Matrix{FT} = zeros(FT, dims)  # ion-ion part of νi_eff [1/s]: the mean ion's self-collision rate
    # the ion composition the refresh saw, record by record with a copy of its density: what the
    # species' Coulomb friction on each other is built from, not the densities as they move in a step
    ion_refresh_records::Vector{IonRecord{FT}} = IonRecord{FT}[]
    ion_n_refresh::Vector{Matrix{FT}} = Matrix{FT}[]

    # Ion transport. The species axis is present from the start so that H⁺, H₃⁺ and
    # Cᶻ⁺ append rather than force a rewrite; `ion_N` and `ion_S` carry species as
    # COLUMNS, which is exactly the multi-RHS layout the batch solve wants. Exactly
    # one column is filled for now — `set_ion_species!` says what a second needs.
    # `ion_N` is gathered from the species store and scattered back around the solve, by the
    # transport's slots in it (`RP.store_layout.transport_slots`).
    ion_species::Vector{IonRecord{FT}} = IonRecord{FT}[]
    ion_N::Matrix{FT} = zeros(FT, prod(dims), 1)   # working densities [m⁻³]
    ion_S::Matrix{FT} = zeros(FT, prod(dims), 1)   # working sources [m⁻³s⁻¹]
    ion_solvers::Vector{SparseLUSolver{FT}} = SparseLUSolver{FT}[]  # one per transport group

    # Spatially-varying diffusion coefficients
    Dpara::Matrix{FT} = zeros(FT, dims)  # Parallel diffusion coefficient [m²/s]
    Dpara_cond::Matrix{FT} = zeros(FT, dims)  # what u∥ and Te conduct with along B, ≥ Dpara [m²/s]
    Dpara_cond_i::Matrix{FT} = zeros(FT, dims)  # the ions' own along B, Tᵢ/(m̄ᵢ(ν_in + ν_birth + ν_ii)) under ¼v̄ᵢL_c [m²/s]
    Dperp::Matrix{FT} = zeros(FT, dims)  # Perpendicular diffusion coefficient [m²/s]

    # turbulent diffusion coefficients
    L_mixing::Matrix{FT} = zeros(FT, dims)          # Length of field line mixing [m]
    Dpol_turb::Matrix{FT} = zeros(FT, dims)       # the turbulent E×B mixing's diffusivity along b̂_pol, the one entry of its tensor [m²/s]

    DRR_turb::Matrix{FT} = zeros(FT, dims)  # R-R component of turbulent diffusion tensor
    DRZ_turb::Matrix{FT} = zeros(FT, dims)  # R-Z component of turbulent diffusion tensor
    DZZ_turb::Matrix{FT} = zeros(FT, dims)  # Z-Z component of turbulent diffusion tensor

    # Diffusion tensor components
    DRR::Matrix{FT} = zeros(FT, dims)    # R-R component of diffusion tensor
    DRZ::Matrix{FT} = zeros(FT, dims)    # R-Z component of diffusion tensor
    DZZ::Matrix{FT} = zeros(FT, dims)    # Z-Z component of diffusion tensor

    # Coefficient Tensor
    CTRR::Matrix{FT} = zeros(FT, dims)    # R-R component of coefficient tensor
    CTRZ::Matrix{FT} = zeros(FT, dims)    # R-Z component of coefficient tensor
    CTZZ::Matrix{FT} = zeros(FT, dims)    # Z-Z component of coefficient tensor

    # The wall faces are geometry, built once at `initialize!`; every wall-aware operator and
    # ledger of the run reads them from here. The operators themselves live on `Operators`.
    wall_faces::Vector{WallFace{FT}} = WallFace{FT}[]
end

# Constructor with separate dimensions
function Transport{FT}(dimensions::Tuple{Int, Int}; Dpara0::FT = FT(1.0), Dperp0::FT = FT(0.1)) where {FT <: AbstractFloat}
    return Transport{FT}(dims = dimensions, Dpara0 = Dpara0, Dperp0 = Dperp0)
end
function Transport{FT}(NR::Int, NZ::Int; Dpara0::FT = FT(1.0), Dperp0::FT = FT(0.1)) where {FT <: AbstractFloat}
    return Transport{FT}(dims = (NR, NZ), Dpara0 = Dpara0, Dperp0 = Dperp0)
end


"""
    IonCarriageSource

What moved the ion densities this step, and so what carries their u∥ and Tᵢ (`ion_carriage.jl`):
[`NotCarried`](@ref), [`CarriedByIonOperators`](@ref) or [`CarriedByElectronOperators`](@ref).
"""
abstract type IonCarriageSource end

"Nothing moved the ion densities this step: u∥ and Tᵢ are not carried."
struct NotCarried <: IonCarriageSource end

"The ion continuity's own operators moved them: each transport group's diffusion, the ion velocity's convection."
struct CarriedByIonOperators <: IonCarriageSource end

"The ions are slaved to the electrons (`update_ni_independently = false`): the electrons' operators moved them."
struct CarriedByElectronOperators <: IonCarriageSource end

"""
    ConductionExcess{FT}

Where a transport group's ions conduct along B with more than their particles diffuse with: the excess
coefficient `Δ = max(D_cond, D_part) − D_part` on the grid, the direction `(bR, bZ)` it is along, and the
wall-pattern buffer `A` its density-weighted operator is assembled into when the carriage is built
([`conduction_excess_operator!`](@ref)).
"""
struct ConductionExcess{FT <: AbstractFloat}
    Δ::Matrix{FT}
    bR::Matrix{FT}
    bZ::Matrix{FT}
    A::DiscretizedOperator{FT}
end

"""
    IonCarriagePart{FT}

One transport group's share of the ion carriage: its species (columns of the transport's list), the
density diffusion its densities were moved with (`A_part`, on the wall pattern) and, where the ions
conduct along B with more than that, the excess (`excess`, a [`ConductionExcess`](@ref); `nothing` where
no node differs).
"""
struct IonCarriagePart{FT <: AbstractFloat}
    sids::Vector{Int}
    A_part::DiscretizedOperator{FT}
    excess::Union{Nothing, ConductionExcess{FT}}
end

"""
    IonCarriage{FT}

The operators that moved the ion densities this step, published by that move (the ion continuity, or
the slaved step) and retracted at the start of the next ([`retract_ion_carriage!`](@ref)), with the
buffers the momentum and heat carriage are written into. `group_buffers` hold what the parts point to,
per group the density diffusion, the conduction excess's operator and its coefficient, kept from step to
step.
"""
@kwdef mutable struct IonCarriage{FT <: AbstractFloat}
    dims::Tuple{Int, Int}
    source::IonCarriageSource = NotCarried()
    parts::Vector{IonCarriagePart{FT}} = IonCarriagePart{FT}[]
    A_conv::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)   # the ion velocity's face-flux divergence
    convec::Bool = false                                               # whether `A_conv` moved them
    div_u::Matrix{FT} = zeros(FT, dims)                                # ∇·u of that velocity
    group_buffers::Vector{Tuple{DiscretizedOperator{FT}, DiscretizedOperator{FT}, Matrix{FT}}} =
        Tuple{DiscretizedOperator{FT}, DiscretizedOperator{FT}, Matrix{FT}}[]
    M_rho::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)     # what u∥ is carried with, by mass
    A_adv_rho::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)
    M_n::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)       # what Tᵢ is carried with, by number
    A_adv_n::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)
    div_u_n::Matrix{FT} = zeros(FT, dims)                              # the compression per ion: the moving part's
end

"""
    Operators{FT<:AbstractFloat}

Contains the numerical operators used in the simulation.

Fields include various matrices for solving different parts of the model.
"""
@kwdef mutable struct Operators{FT <: AbstractFloat}
    # Dimensions
    dims::Tuple{Int, Int} # (NR, NZ)

    # Identity matrix
    II::SparseMatrixCSC{FT, Int} = sparse(one(FT) * I, prod(dims), prod(dims))

    # The LHS buffer every implicit in-wall electron solve (ne, u∥, Te) assembles into, on the
    # wall pattern (`initialize_operators!`): only values are rewritten, so each solver keeps its
    # symbolic analysis. After a step it holds the last solve's matrix.
    A_LHS::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)

    # The electron in-wall operators, allocated once on the wall pattern and refreshed in place:
    # `A_conv_e` (face-flux divergence of the electron velocity), `A_diffu_e` (reflective
    # ∇·D∇) and ∇·u_e by `cache_electron_operators!` at the end of every
    # `update_transport_quantities!`; `A_adv_e` ((u·∇), from `A_conv_e` and the CURRENT ne) by
    # `ue_Te_operators` at each use. The wall enters the continuity solve as diagonal terms.
    A_conv_e::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)
    # The `flags.upwind` `A_conv_e` was built with. A consumer cannot tell a central divergence
    # from an upwind one by looking at it, so it checks this against the current flag
    # (`electron_operator_cache`) instead of applying a cache built for the other scheme.
    A_conv_e_upwind::Bool = true
    A_diffu_e::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)
    A_adv_e::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)
    # The particle-weighted operator of `A_diffu_e` and the CURRENT ne, what u∥ and Te diffuse
    # with (`ue_Te_operators`). The name is its two parts: the viscosity
    # (conduction for Te), (1/n)∇·(nD∇f), plus advection by the diffusive drift, −v_D·∇f with
    # v_D = −D∇n/n. `A_diffu_e`, ∇·(D∇f), equals the sum only at uniform ne.
    A_visc_drift_e::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)
    # What u∥ and Te conduct with beyond what the particles' diffusion carries them with, the density
    # inside the coefficient, on the nodes above the floor (`A_cond_excess_e_nodes`), at the ne of the
    # refresh: ∇·(nₑ ΔD b̂b̂ ∇·), ΔD = `Dpara_cond − Dpara`, built only where some node differs
    # (`A_cond_excess_e_active`); with the particles' diffusion off, the whole tensor's
    # (`A_cond_excess_e_whole`). `ue_Te_operators` adds it over the CURRENT ne
    # (`add_conduction_excess!`), refreshing it first if a node crossed the floor or the mode changed.
    A_cond_excess_e::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)
    A_cond_excess_e_active::Bool = false
    A_cond_excess_e_whole::Bool = false
    A_cond_excess_e_nodes::BitVector = falses(prod(dims))
    div_ue::Matrix{FT} = zeros(FT, dims)

    # What moved the ion densities this step, and the buffers the ions' u∥ and Tᵢ are carried with
    # (`ion_carriage.jl`); allocated on the wall pattern by `initialize_operators!`
    ion_carriage::IonCarriage{FT} = IonCarriage{FT}(dims = dims)

    # Basic differential operators (2nd-order central difference)
    ∂R::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims) # Radial derivative operator ∂R
    𝐽⁻¹∂R_𝐽::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims) # [(1/𝐽)(∂/∂R)*(𝐽 f)] operator
    ∂Z::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims) # Vertical derivative operator ∂Z

    # Operator for magnetic field solver
    ΔGS::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims) # Grad-Shafranov operator
    # ΔGS never changes during a run, so it is factorized once, on its first solve.
    ΔGS_solver::SparseLUSolver{FT} = SparseLUSolver{FT}()
    # The combined momentum–Ampère system: fixed inside a step's Picard loop, so it is
    # factorized once per step and every iteration only back-substitutes. Its matrix is
    # `uψ_block`, built on its first use with a fixed pattern, so each step refactorizes the
    # values only; `A_u` (𝟙 + Δt θ (ν + u·∇) on the wall pattern) is its u∥ part.
    uψ_solver::SparseLUSolver{FT} = SparseLUSolver{FT}()
    uψ_block::Union{Nothing, CoupledBlock{FT}} = nothing
    A_u::DiscretizedOperator{FT} = DiscretizedOperator{FT}(dims)

    # Cached linear solvers (numerics/linear_solvers.jl) — one per equation, so each
    # sees a step-stable sparsity pattern and the lu! symbolic-reuse path stays valid
    ne_solver::SparseLUSolver{FT} = SparseLUSolver{FT}()
    Te_solver::SparseLUSolver{FT} = SparseLUSolver{FT}()
    ue_solver::SparseLUSolver{FT} = SparseLUSolver{FT}()
    # the ions' u∥ and Tᵢ, once they are carried (`update_ui_para!`, `update_Ti!`)
    ui_solver::SparseLUSolver{FT} = SparseLUSolver{FT}()
    Ti_solver::SparseLUSolver{FT} = SparseLUSolver{FT}()
    # Neutral fill gas. The sparsity pattern is fixed by the wall geometry and only
    # the values move with D, so the symbolic analysis is reusable every step.
    gas_solver::SparseLUSolver{FT} = SparseLUSolver{FT}()

    # RHS vectors for electron continuity equation
    RHS::Matrix{FT} = zeros(FT, dims) # Generic RHS placeholder
    neRHS_diffu::Matrix{FT} = zeros(FT, dims)  # Diffusion term
    neRHS_convec::Matrix{FT} = zeros(FT, dims) # Convection term
    neRHS_src::Matrix{FT} = zeros(FT, dims)    # Source term
end

# Constructor with separate dimensions
function Operators{FT}(dimensions::Tuple{Int, Int}) where {FT <: AbstractFloat}
    return Operators{FT}(dims = dimensions)
end
function Operators{FT}(NR::Int, NZ::Int) where {FT <: AbstractFloat}
    return Operators{FT}(dims = (NR, NZ))
end


"""
    ReactionCounts{FT}(dims)

**How many events of each reaction happened during the step in progress**, per
unit volume: `[events m⁻³]`, one field per channel.

A count, not a rate, and deliberately so. A rate invites the question *at which
instant* — `tⁿ`? `tⁿ⁺¹`? — which for a θ-scheme has the awkward answer "the step
average, nominally at `tⁿ + θΔt`". A count has no such question, because it is a
definite integral over the step:

```
    N_iz = ∫ₜⁿ^ₜⁿ⁺¹ ν_en_iz·nₑ(t) dt ≈ Δt·ν_en_iz·[(1−θ)nₑⁿ + θnₑⁿ⁺¹]
```

θ then controls only how *accurately* that integral is evaluated, not what it
means. It is also what every consumer wants: each one formed `Δt·R` from the
rate this replaces.

Not to be confused with the **reaction rate COEFFICIENTS** (`RP.eRRCs`,
`RP.iRRCs`), the `⟨σv⟩` tables loaded from disk.

See [`ReactionState`](@ref) for why these are stored rather than recomputed, and
[`REACTION_STOICHIOMETRY`](@ref) for how a species source is read off them.
"""
@kwdef mutable struct ReactionCounts{FT <: AbstractFloat}
    dims::Tuple{Int, Int}
    "e + H₂ → 2e + H₂⁺"
    iz::Matrix{FT} = zeros(FT, dims)
    "e + H₂ → 2e + H⁺ + H⁰"
    diz::Matrix{FT} = zeros(FT, dims)
    # Recomb_H2Ion, Recomb_H3Ion append here — see Electron_RRCs, which already
    # loads both tables.
end

"""
    ReactionState{FT}(dims)

Everything the reaction bookkeeping owns. `counts` is the only member today;
`counters` — the cumulative per-channel tallies that
[`ParticleNumberTracker`](@ref) currently keeps per *species* — is the natural
next one, which is why this is a namespace and not a bare field.

Deliberately **not** called `sources`: a source term in a transport equation may
one day come from something that is not a reaction at all (gas puffing, a beam),
and that word should stay available for it.

## Why the counts are stored instead of recomputed

**Every species source is a contraction of these counts with integer
stoichiometry**, `ΔNₛ = Σₖ νₖ,ₛ Nₖ`, with `ν` from
[`REACTION_STOICHIOMETRY`](@ref). Two species therefore *cannot* disagree about
how many events happened: they read the same `Nₖ` and multiply by a constant.

That identity used to be maintained by having each equation rebuild the count for
itself, which was correct only while an unwritten ordering rule held. It did not
hold. The electron equation charged itself `Δt·ν·[(1−θ)nⁿ + θnⁿ⁺¹]`, while

- the ion source used `Δt·ν·nⁿ⁺¹` — the electron solve had already returned, so
  that is what `plasma.ne` held — and
- the neutral-gas sink used `Δt·ν·nⁿ⁺¹` too
  ([`update_neutral_H2_gas_density!`](@ref)),

so at the default `θ = ½` the plasma gained more ions than electrons and burned
more gas than it ionized. The gas docstring warns against exactly this ("breaks
nuclei conservation … overshot the electron supply limit by 7 %") while doing it.

## What this buys, and what it does not

It does **not** make the count more accurate — that is the θ question, settled by
[`ImplicitWeights`](@ref). It makes electrons, ions and neutrals agree, which is
a conservation law rather than an accuracy matter and must hold exactly at every
Δt, θ and resolution.

Ordering is reduced, not abolished:

- **among consumers** it is gone — they read one array, so any order gives
  bit-identical answers;
- **producer before consumers** remains, because nothing can know how many events
  happened before the equation that determines them is solved. That is now one
  constraint in one place and it is *checked* by `step` rather than assumed, so a
  stale read raises instead of quietly halving a source.

## Adding a channel

A field in [`ReactionCounts`](@ref), a row in `REACTION_STOICHIOMETRY`, a term in
each accessor. The axis does not move. Note that recombination is a **sink**, so
it takes `θ_imp.decay` where ionization takes `θ_imp.growth`, and it is nonlinear
in `nₑnᵢ` where ionization is linear in `nₑ`.
"""
@kwdef mutable struct ReactionState{FT <: AbstractFloat}
    dims::Tuple{Int, Int}
    """
    Which channels of `counts` describe the advance in progress.

    Per channel, not one flag for the struct, because validity belongs on the same
    axis the counts do. Today one producer writes every channel and the two are
    equivalent — but a channel whose rate is only knowable later (recombination
    treated implicitly in `nᵢ`, a wall-recycling channel) would break that, and a
    single flag would report "valid" while one entry was a step old. `reset!`
    zeroes the arrays too, so such an entry would read as *no events* rather than
    as last step's — quieter, and no less wrong.
    """
    published::Set{Symbol} = Set{Symbol}()
    counts::ReactionCounts{FT} = ReactionCounts{FT}(dims = dims)
    # cumulative::ReactionTotals{FT} — running tallies, today in Ntracker
end

"""
    REACTION_STOICHIOMETRY

Particles created per event, per channel — the `νₖ,ₛ` of
[`ReactionState`](@ref).

The electron, H₂ and ion columns are what the accessors in `reactions.jl` contract
against (`net_electron_count`, `net_H2_gas_count`, `net_ion_count` are generated from them);
`.θ` names the quadrature. Ions are keyed by [`SpeciesKey`](@ref).

| channel | e | H₂⁺ | H₃⁺ | H⁺ | H₂ | H⁰ | `θ` family |
|---|---|---|---|---|---|---|---|
| `iz` — e + H₂ → 2e + H₂⁺ | +1 | +1 | | | −1 | | `:growth` |
| `diz` — e + H₂ → 2e + H⁺ + H⁰ | +1 | (+1)¹ | | +1 | −1 | +1 | `:growth` |
| *`rec_H2` — e + H₂⁺ → 2H⁰* | −1 | −1 | | | | +2 | `:decay` |
| *`rec_H3` — e + H₃⁺ → H₂ + H⁰* | −1 | | −1 | | +1 | +1 | `:decay` |

(italic rows are not implemented; the table records the intent so the
stoichiometry is settled before the rates arrive.)

¹ `diz`'s true ion is H⁺ (`H[1]`), in its own column. The `ions` field below books it
to H₂⁺ (`H2[1]`) instead — an INTERIM, not a correction to this row — because
`set_ion_species!` refuses a second species. See the comment on
`REACTION_STOICHIOMETRY.diz`.

`θ` names the [`ImplicitWeights`](@ref) member the channel's quadrature uses —
see [`reaction_θ`](@ref). It is data rather than a line in the producer so that a
`:decay` channel picks up backward Euler by existing, and so that a consumer that
cares how the integral was evaluated can ask instead of assume.
"""
const REACTION_STOICHIOMETRY = (
    iz = (electron = 1, H2_gas = -1, ions = (species_key(Particles.H2[1]) => 1,), θ = :growth),
    # Dissociative ionization: e + H₂ → 2e + H⁺ + H⁰. One electron like `iz`, one H₂
    # destroyed, and one H⁰ that nothing tracks yet (which is why there is no H⁰ column).
    #
    # ⚠ The ion is H⁺, and this row says H₂⁺ ON PURPOSE. `set_ion_species!` refuses a
    # second species (its docstring names the blockers), so an `H[1]` here would
    # create electrons with no ion and break quasi-neutrality. Carrying the charge on the
    # H₂⁺ column keeps the electron count, the charge and nuclei conservation all exact
    # and gets only the ion MASS wrong, for ≤8 % of ions at high E/p and exactly none
    # below 35 eV impact. Change to `H[1]` when multi-species ion transport lands.
    #
    # THIS COMMENT IS THE ANCHOR for that change. Every other site that follows the
    # interim carries the tag `INTERIM(diz-ion-species)` and points back here instead of
    # restating the rationale, so `grep -rn "INTERIM(diz-ion-species)" src/` enumerates
    # the full change list rather than leaving it to be rediscovered.
    diz = (electron = 1, H2_gas = -1, ions = (species_key(Particles.H2[1]) => 1,), θ = :growth),
)

"""
    ImplicitWeights{FT}(; transport, growth, decay, gas, circuit)

The `θ` of the θ-scheme `(𝐈 − θΔt𝐀)fⁿ⁺¹ = fⁿ + (1−θ)Δt𝐀fⁿ`, one per family of
terms — `0` forward Euler, `½` Crank-Nicolson, `1` backward Euler.

**The families are split by the character of the operator, above all by the SIGN
of its eigenvalue**, because that is what decides which scheme is right:

| field | terms | λ | default |
|---|---|---|---|
| `transport` | `∇·(𝐃∇f)`, `∇·(f𝐮)` in the `nₑ`, `nᵢ`, `Tₑ` equations | `< 0`, well-resolved | `½` |
| `growth` | ionization — the `+ν_en_iz_tot` source | **`> 0`** | `½` |
| `decay` | the parallel momentum equation, which its friction dominates | `< 0`, stiff | `1` |
| `gas` | neutral-gas diffusion | `< 0`, stiff | `1` |
| `circuit` | the coils' resistive term `R I`, below and above the Ampère gate | `< 0` | `1` |

**Decay (`λ < 0`) wants BE.** With `g(z) = (1 + (1−θ)z)/(1 − θz)`, `z = λΔt`:
`g → 0` as `z → −∞` for BE (L-stable) but `g → −1` for CN, so a stiff mode rings
from step to step instead of damping. Saturation makes the same point exactly —
for `du/dt = −νu + S` with `u∞ = S/ν`,

```
BE:  uⁿ⁺¹ = (uⁿ + ΔtS)/(1 + Δtν)   ──Δt→∞──▶  u∞          lands on it
CN:  uⁿ⁺¹ − u∞ = −(uⁿ − u∞)        ──Δt→∞──▶  rings about it forever
```

**Growth (`λ > 0`) wants CN, and this is the reverse of the usual argument.**
A-stability does not apply: the true solution grows, so `|g| > 1` is correct.
What matters is that `g` stay positive and finite, and there BE is the *weaker*
scheme — its pole sits at `Δtν = 1` against CN's at `2`, and it is first-order
where CN is second:

| | positive and finite for | order | `z` = 0.1 | `z` = 0.5 |
|---|---|---|---|---|
| FE | **all** `z > 0` | `O(Δt)` | `−0.47 %` | `−9.0 %` |
| CN | `z < 2` | `O(Δt²)` | **`+0.01 %`** | **`+1.1 %`** |
| BE | `z < 1` | `O(Δt)` | `+0.54 %` | `+21 %` |

CN is chosen because that is where the discharge lives: `Δt = 10 µs` and
`ν_iz` = 1e4–5e4 s⁻¹ puts `z` at 0.1–0.5, and CN is the only one of the three
inside 1 % there. **FE's unconditional positivity is a real argument** — a
negative density is a different kind of failure, not a larger error — but the
crossover where FE becomes the more accurate of the two is `z* = 1.41`, i.e.
`ν_iz > 1.4e5 s⁻¹`, three times above the measured range.

Past `z ~ 1` none of the three is usable (FE is `−26 %` at `z = 1`). The right
answer there is not a θ at all: this diagonal is local, linear and scalar with
the rate frozen over the step, so its exact factor `exp(νΔt)` is available for
one `exp()` — unconditionally positive *and* exact. That is an
exponential-integrator split rather than a weight, so it is recorded here and
not implemented. Measurements: `internal/docs/figs/theta_atomic_be_vs_cn.jl`.

**One family, one weight, everywhere it appears.** `ν_iz` is a sink in the
electron equation and a source in the ion equation; both read `growth`, so one
ionization event cannot make an electron and an ion at different rates. That
identity is exact in the continuous equations and it is this struct's job to
keep it exact in the discrete ones — see `ionization_source_density`. Likewise u∥
reads `decay` and the coils read `circuit` on both sides of the Ampère gate, in
`update_ue_para!` and `advance_coils!` below it and in the coupled solve above it.
The circuits take the applied voltage at mid-step, so `circuit = ½` makes them
second order.

Terms that are not θ-weighted at all do not appear here. `Tₑ`'s dilution and
atomic power terms are wholly explicit inside `ePowers.tot`; were they made
implicit they would join `decay`.

Weights are validated on construction *and* on assignment, so
`RP.flags.θ_imp.transport = 1.5` fails where it was written rather than as a
growing mode ten thousand steps later.
"""
mutable struct ImplicitWeights{FT <: AbstractFloat}
    transport::FT
    growth::FT
    decay::FT
    gas::FT
    circuit::FT

    function ImplicitWeights{FT}(transport, growth, decay, gas, circuit) where {FT <: AbstractFloat}
        w = (
            transport = FT(transport), growth = FT(growth),
            decay = FT(decay), gas = FT(gas), circuit = FT(circuit),
        )
        for (name, θ) in pairs(w)
            _check_implicit_weight(FT, name, θ)
        end
        return new{FT}(w...)
    end
end

function _check_implicit_weight(::Type{FT}, name::Symbol, θ) where {FT <: AbstractFloat}
    isfinite(θ) && zero(FT) <= θ <= one(FT) || throw(
        ArgumentError(
            "θ_imp.$name = $θ is not a θ-scheme weight: it must lie in [0, 1], " *
                "where 0 is forward Euler, ½ Crank-Nicolson and 1 backward Euler"
        )
    )
    return θ
end

function ImplicitWeights{FT}(;
        transport = FT(0.5), growth = FT(0.5), decay = FT(1.0), gas = FT(1.0), circuit = FT(1.0)
    ) where {FT <: AbstractFloat}
    return ImplicitWeights{FT}(transport, growth, decay, gas, circuit)
end

function Base.setproperty!(w::ImplicitWeights{FT}, name::Symbol, θ) where {FT <: AbstractFloat}
    return setfield!(w, name, _check_implicit_weight(FT, name, FT(θ)))
end

"""
    OuterSolvePolicy

How the coupled solve closes its outer unknowns, the edge flux and the coil currents. The
choice is a type, resolved where the solve builds its stepper (`outer_stepper`); the
evaluation, the stopping test and the acceptance are written once and never learn which policy
runs. [`AndersonOuterSolve`](@ref) is the default; [`DirectOuterSolve`](@ref) is the reference.
"""
abstract type OuterSolvePolicy end

"""
    AndersonOuterSolve(; memory = 8, relaxation_w = 0.5)

Iterate the outer map with Anderson mixing over the last `memory` iterates. `memory = 0` is the
relaxed iteration x + w f, the edge flux weighted by `relaxation_w` (the coils by 1; a weight
above 1 over-relaxes). **The default:** a few block solves per step.
"""
struct AndersonOuterSolve <: OuterSolvePolicy
    memory::Int
    relaxation_w::Float64

    function AndersonOuterSolve(memory::Integer, relaxation_w::Real)
        memory >= 0 || throw(ArgumentError("AndersonOuterSolve: memory = $memory; it must be at least 0 (0 is the relaxed iteration)"))
        w = Float64(relaxation_w)   # checked as stored
        (isfinite(w) && w > 0) || throw(ArgumentError("AndersonOuterSolve: relaxation_w = $relaxation_w; it must be finite and positive"))
        return new(Int(memory), w)
    end
end
AndersonOuterSolve(; memory::Integer = 8, relaxation_w::Real = 0.5) = AndersonOuterSolve(memory, relaxation_w)

"""
    DirectOuterSolve()

Solve the step's outer map without iterating: its linear part T assembled
(`coupled_map_jacobian`) and Newton's step taken on it (`NewtonStepper`). Exact for the step's
equations whatever T's eigenvalues, so long as none is 1, so it is the reference against which
[`AndersonOuterSolve`](@ref) is measured. It costs N_b + N_c back-substitutions per step (edge
nodes and coils), which suits tests and coarse grids.
"""
struct DirectOuterSolve <: OuterSolvePolicy end

"""
    PicardSettings{FT}(; method = AndersonOuterSolve(), tolerance = 1e-3, max_iter = 20,
                       E_floor = 1e-6, I_floor = 1e-6)

The settings of the coupled solve's outer iteration, `flags.ampere_picard`, which
`solve_timestep!` hands to `solve_combined_momentum_Ampere_equations_with_coils!` as
`NamedTuple(settings)...`: the [`OuterSolvePolicy`](@ref), the `tolerance` on the residual as a
fraction of what the step induces, the most block solves per step, and the absolute floors of
the field [V/m] and coil-current [A] residuals.

Checked on construction and on assignment, as `ImplicitWeights` is:
`RP.flags.ampere_picard.max_iter = 0` fails where it is written.
"""
mutable struct PicardSettings{FT <: AbstractFloat}
    method::OuterSolvePolicy
    tolerance::FT
    max_iter::Int
    E_floor::FT
    I_floor::FT

    function PicardSettings{FT}(method, tolerance, max_iter, E_floor, I_floor) where {FT <: AbstractFloat}
        s = (
            method = method, tolerance = FT(tolerance), max_iter = Int(max_iter),
            E_floor = FT(E_floor), I_floor = FT(I_floor),
        )
        for (name, v) in pairs(s)
            _check_picard_setting(FT, name, v)
        end
        return new{FT}(s...)
    end
end

function PicardSettings{FT}(;
        method = AndersonOuterSolve(), tolerance = FT(1.0e-3), max_iter = 20, E_floor = FT(1.0e-6), I_floor = FT(1.0e-6),
    ) where {FT <: AbstractFloat}
    return PicardSettings{FT}(method, tolerance, max_iter, E_floor, I_floor)
end

function _check_picard_setting(::Type{FT}, name::Symbol, v) where {FT <: AbstractFloat}
    ok, range = if name === :method
        v isa OuterSolvePolicy, "an OuterSolvePolicy, such as AndersonOuterSolve() or DirectOuterSolve()"
    elseif name === :max_iter
        v >= 1, "at least 1"
    else   # tolerance and the floors
        isfinite(v) && v >= zero(FT), "finite and at least 0"
    end
    ok || throw(ArgumentError("ampere_picard.$name = $v is out of range: it must be $range"))
    return v
end

function Base.setproperty!(s::PicardSettings{FT}, name::Symbol, v) where {FT <: AbstractFloat}
    # a policy is checked before conversion: converting a Symbol to one would only fail obscurely
    name === :method && return setfield!(s, name, _check_picard_setting(FT, name, v))
    return setfield!(s, name, _check_picard_setting(FT, name, convert(fieldtype(typeof(s), name), v)))
end

Base.NamedTuple(s::PicardSettings) = NamedTuple{fieldnames(typeof(s))}(ntuple(i -> getfield(s, i), fieldcount(typeof(s))))

"""
    TimeScheme

Which algorithm advances a family of terms. [`ImplicitWeights`](@ref) says *how
much* weight a θ-scheme gets; this says *whether a θ-scheme is what runs*.

| value | update | families today |
|---|---|---|
| `ForwardEuler` | the term enters the RHS unweighted | `atomic` |
| `Theta` | `θ_imp.<family>` is read | `transport`, `growth`, `decay`, `gas` |
| `ExpRB` | `bern(λΔt)` on the diagonal | — (opt-in) |

`ExpRB` is exponential Rosenbrock–Euler, `y ← y + Δt·f(y)/bern(λΔt)` with
`bern(z) = z/(eᶻ−1)` ([`exprb_bern`](@ref)). It solves the local linearisation exactly
at every `Δt`, so growth costs it nothing — where every θ has a pole (BE at `z = 1`,
CN at `z = 2`), past which the density comes back negative.

Order is **one**, not two: second order needs `λ = ∂f/∂y` exactly, and `λ` here is
one diagonal entry. The gain is at `|z| ≫ 1`; as `Δt → 0`,
`θ_fit(z) = ½ − z/12 + O(z³)` makes it Crank–Nicolson anyway.
"""
@enum TimeScheme ForwardEuler Theta ExpRB

"""
    LinearResponseDepth

How much of `∂f/∂y` goes into the `λ` that [`ExpRB`](@ref TimeScheme) puts in
`bern(λΔt)`. Orthogonal to [`TimeScheme`](@ref): that names the integrator, this its
input.

`y` reaches `f` twice — written down as a factor (`ν·y`), and hidden inside `ν(Ē(y))`:

| value | paths differentiated |
|---|---|
| `PartialLinearResponse` | the written-down factor only; every `ν` held fixed |
| `FullLinearResponse` | that **plus** `∂ν/∂y` from the rate tables |

A superset, not an alternative. "Full" is complete for one variable's own equation;
the off-diagonal `∂fᵢ/∂yⱼ` is outside both, and outside any diagonal scheme.

Truncating is what buys a sign guarantee: `PartialLinearResponse` sums non-negative
rates, so `λ ≤ 0` structurally and it has no growth branch to exponentiate.
`FullLinearResponse` does — real physics, and also where a stale slope costs the
most. Neither is uniformly better, so the default is the one that assumes less.

The continuity equation cannot tell them apart: `∂ν_en_iz_tot/∂n = 0` exactly, so
both give `λ = ν_en_iz_tot` — bit for bit.
"""
@enum LinearResponseDepth PartialLinearResponse FullLinearResponse

"""
    TimeSchemes(; transport, growth, decay, gas, atomic)

The [`TimeScheme`](@ref) each family runs, sibling of [`ImplicitWeights`](@ref)
and split into the same families — because that split is by the character of the
operator, which is exactly the line `ExpRB` can and cannot cross.

Defaults reproduce current behaviour term for term, so a fresh object is inert.
`atomic` starts at `ForwardEuler` while everything else starts at `Theta`: Tₑ's
atomic power is not weakly weighted today, it is *unweighted*.

**What throws.** `transport` and `gas` cannot take `ExpRB`: `bern(z)` fits one diagonal
entry, and a diffusion operator's stiff mode `~4D/h²` belongs to the mesh, not to any
cell. `atomic = Theta` throws because `θ_imp` has no `atomic` member to read.
`ForwardEuler` throws on every family but `atomic`, since those solvers branch on
`ExpRB` and otherwise consult `θ_imp` — the value would be ignored, not obeyed.
Unweighted stepping is `flags.Implicit = false`, a separate question.

Validated on assignment, like [`ImplicitWeights`](@ref): a configuration mistake
should fail where it was written.
"""
mutable struct TimeSchemes
    transport::TimeScheme
    growth::TimeScheme
    decay::TimeScheme
    gas::TimeScheme
    atomic::TimeScheme

    function TimeSchemes(transport, growth, decay, gas, atomic)
        s = (
            transport = transport, growth = growth, decay = decay,
            gas = gas, atomic = atomic,
        )
        for (name, scheme) in pairs(s)
            _check_time_scheme(name, scheme)
        end
        return new(s...)
    end
end

function TimeSchemes(;
        transport = Theta, growth = Theta, decay = Theta,
        gas = Theta, atomic = ForwardEuler
    )
    return TimeSchemes(transport, growth, decay, gas, atomic)
end

function _check_time_scheme(name::Symbol, scheme::TimeScheme)
    if scheme === ExpRB && (name === :transport || name === :gas)
        throw(
            ArgumentError(
                "scheme.$name = ExpRB is not available: ExpRB fits the LOCAL (diagonal) " *
                    "eigenvalue, and $name is a nonlocal operator whose stiff mode ~4D/h² " *
                    "belongs to the mesh, not to any one cell — no per-cell fit can see it. " *
                    "Use Theta (θ_imp.$name)."
            )
        )
    elseif scheme === Theta && name === :atomic
        throw(
            ArgumentError(
                "scheme.atomic = Theta is not available: θ on the linearised atomic power " *
                    "is design note §3.1, and ExpRB gets the fitted weight from the same " *
                    "Jacobian — a constant θ buys nothing here that bern(z) does not. Use " *
                    "ExpRB, or ForwardEuler for the current behaviour. (θ_imp has no " *
                    "`atomic` member by design.)"
            )
        )
    elseif scheme === ForwardEuler && name !== :atomic
        throw(
            ArgumentError(
                "scheme.$name = ForwardEuler is not available: the $name solvers branch on " *
                    "ExpRB and otherwise read θ_imp.$name, so this value would be ignored " *
                    "rather than obeyed — growth would still run at θ_imp.growth and decay " *
                    "at backward Euler. Unweighted stepping is `flags.Implicit = false`, " *
                    "which is a different question. Use Theta or ExpRB."
            )
        )
    end
    return scheme
end

function Base.setproperty!(s::TimeSchemes, name::Symbol, scheme::TimeScheme)
    return setfield!(s, name, _check_time_scheme(name, scheme))
end

"""
    SimulationFlags

Contains boolean flags that control various aspects of the simulation.
"""
@kwdef mutable struct SimulationFlags{FT <: AbstractFloat}
    # Method selection flags
    eRRC_method::String = "EoverP_Erg"        # Electron reaction rate coefficient method
    iRRC_method::String = "ud_T"              # Ion reaction rate coefficient method
    upara_or_uRphiZ::String = "upara"         # Velocity representation

    # Visualization flags
    vis1D::Bool = true                        # Enable 1D visualization
    vis2D::Bool = true                        # Enable 2D visualization

    # Physics flags
    diffu::Bool = true                        # Enable diffusion
    convec::Bool = true                       # Enable convection
    upwind::Bool = true                       # Use upwind scheme for convection
    src::Bool = true                          # Enable particle sources
    mean_ExB::Bool = true                     # Include mean ExB drift
    diaMag_drift::Bool = false                # Include diamagnetic drift
    turb_ExB_mixing::Bool = true              # Include turbulent ExB mixing
    # The open-line charge sheets' field (`estimate_electrostatic_field_effects!`): computed when
    # `charge_sheet_field`; its effects are switched one by one by `E_para_cancellation`,
    # `mean_ExB` and `turb_ExB_mixing`. With the field off, `mean_ExB` adds whatever drift is set.
    charge_sheet_field::Bool = true           # Compute the open-line charge sheets' field
    E_para_cancellation::Bool = true          # Its parallel part cancels the driven E∥
    E_para_induction::Bool = true             # The induced Eϕ's parallel part drives u∥ (and the coupled solve)
    ambipolar_coupling::Bool = true           # The ambipolar field couples the species' parallel transport: `ambipolar_weight`, 0 when off
    negative_n_correction::Bool = true             # Correct negative densities
    Te_evolve::Bool = true                    # Evolve electron temperature
    ud_evolve::Bool = true                    # Evolve drift velocity
    Gas_evolve::Bool = true                   # Evolve neutral gas density
    Atomic_Collision::Bool = true             # Include Atomic collisions
    Coulomb_Collision::Bool = true            # Include Coulomb collisions
    Spitzer_Resistivity::Bool = true          # Include Spitzer resistivity

    # Ion dynamics
    update_ni_independently::Bool = true      # Update ion density independently
    Ti_evolve::Bool = true                   # Update ion temperature

    # Whether ion species share one transport operator (see `species.jl`).
    # A TYPE, not a symbol: it dispatches at `ion_transport_groups` and nowhere
    # else, so no solver contains a branch on it.
    ion_transport_policy::IonTransportPolicy = SharedEffectiveTransport()

    # Whether the Bohm channel carries a per-charge 1/Z. Reading Bohm as a random
    # walk of ρ_s gives D_B = Te/(16 Z e B), but NRL p.29 states Bohm itself as
    # ckT/16eB — an electron quantity with no Z. Bohm is an anomalous coefficient,
    # not a derivation, so this is a modelling choice; it is a flag rather than a
    # constant. Default `true` reproduces the existing behaviour, and at Z = 1 the
    # flag is a no-op either way.
    bohm_charge_scaling::Bool = true

    # Impurity pinch: keep the ion-ion friction term in the trace species' flux,
    #     Γ_z = −𝐃[∇n_z − (Z_z/Z_i)(n_z/n_i)∇n_i]
    # so a highly charged impurity is driven UP the bulk gradient. Off by default:
    # the term is real but unvalidated here, and it is comparable to — not small
    # against — the diffusive flux it accompanies (Z_z/Z_i = 6 for C⁶⁺), so
    # turning it on moves results rather than nudging them.
    ion_pinch::Bool = false

    # secondary electron emission by ion impact
    secondary_electron::Bool = true           # Include secondary electron emission
    γ_2nd_electron::FT = FT(0.1)         # Secondary electron emission coefficient

    # Field-related flags
    Ampere::Bool = false                      # Enable Ampere's law (magnetic field update)

    # Transport flags
    Include_heat_flux_term::Bool = false      # Include heat flux term in energy equation
    Include_ud_convec_term::Bool = true       # Include convection term in drift velocity equation
    Include_ud_pressure_term::Bool = true    # Include pressure term in drift velocity equation
    Include_ud_diffu_term::Bool = true        # Include diffusion term in drift velocity equation
    Include_Te_convec_term::Bool = true       # Include convection term in Te equation
    Include_Te_diffu_term::Bool = true        # Include diffusion term in Te equation

    # Artificial limiters to avoid numerical instabilities.
    #
    # Spelled `@NamedTuple{...}` rather than a bare `::NamedTuple`: the bare form is a
    # UnionAll, so `.state` and `.factor` both infer as `Any` and every read is a
    # dynamic lookup — including `if RP.flags.limit_flux.state`, which becomes a
    # dynamic branch. Naming the fields costs nothing and makes `factor` concretely
    # `FT` at the point of use, so callers need no local conversion.
    #
    # The one cost: assignment now needs BOTH fields in THIS order, since `convert`
    # for named tuples matches on the name tuple rather than by name. A partial or
    # reordered update is a `MethodError`, not a silent drop; write it as
    #     RP.flags.limit_flux = merge(RP.flags.limit_flux, (state = false,))
    limit_acceleration::@NamedTuple{state::Bool, factor::FT} = (
        state = true,                         # Enable acceleration limiting
        factor = FT(0.5),                     # Limiting factor (accel < factor*max(u_para))
    )
    limit_flux::@NamedTuple{state::Bool, factor::FT} = (
        state = true,                         # Enable flux limiting
        factor = FT(0.25),                    # ¼ of the Hertz-Knudsen one-way flux ¼·n·v̄
    )
    # How every anisotropic diffusion operator is assembled from its tensor (`assemble_anisotropic_diffusion!`):
    # the nine-point stencil, its negative cross-term pairs limited where neighbouring ne differ
    # by more than `max_ratio` (`LimitedNinePoint`), or nowhere (`NinePoint`)
    anisotropic_discretization::AnisotropicDiscretization = LimitedNinePoint()
    # u∥ and Te relaxed implicitly where there is almost no plasma (`vacuum_relaxation_weights`):
    # u∥ → 0 and Te → the density-weighted local mean; nothing changes at ne ≥ 100·factor
    vacuum_relaxation::@NamedTuple{state::Bool, factor::FT} = (
        state = true,                         # Enable the relaxation
        factor = FT(1.0e2),                   # n_vac [m⁻³]: the density it acts below
    )

    # Numerical settings
    Ampere_nstep::Int = 10                    # Not used: Ampère runs every step and Eϕ_coils_pla is the change over one step
    FLF_nstep::Int = 10                       # Steps between field line following updates
    field_line_tracer::FieldLineTracer = MarchingSquaresTracer()   # how field-line following traces: `numerics/field_lines/field_line_tracer_policies.jl`
    closed_surface_flow::ClosedSurfaceFlow = FreeParallelFlow()   # how electrons flow on closed surfaces: `numerics/field_lines/closed_surface_flux_types.jl`
    vertical_field_control::VerticalFieldControl = NoVerticalFieldControl()   # an ideal external vertical field holding the column: `control/ideal_vertical_field_types.jl`
    mean_sheet_field::MeanSheetFieldPolicy = LocalPitch()   # how the open-line charge sheets' mean field is shaped: `physics/mean_sheet_field_policies.jl`
    Implicit::Bool = true                     # Use implicit methods
    # θ of the θ-scheme, one per family of terms, split by the sign and stiffness
    # of the operator — see `ImplicitWeights`. Replaces the single `Implicit_weight`
    # that transport, atomic rates and the ledger all used to share, the separate
    # `θ_gas` that had already broken out of it, and an inline `θu = 1`.
    θ_imp::ImplicitWeights{FT} = ImplicitWeights{FT}()
    # WHICH algorithm each family runs, where `θ_imp` says how much weight a
    # θ-scheme gets. Orthogonal: `θ_imp.<family>` is read only where
    # `scheme.<family> == Theta`. Defaults reproduce current behaviour — see
    # `TimeSchemes`, and `validate_scheme_flags` for the combinations refused.
    scheme::TimeSchemes = TimeSchemes()
    exprb_eigenvalue::LinearResponseDepth = PartialLinearResponse  # how completely λ is assembled
    Adapt_dt::Bool = false                    # Use adaptive time stepping

    # Temperature limits
    min_Te::FT = FT(0.001)                   # Minimum electron temperature (eV)
    max_Te::FT = FT(500.0)                   # Maximum electron temperature (eV)

    # Global force balance
    Global_JxB_Force::Bool = false        # Include global toroidal force balance

    # Control system
    Control::Dict{Symbol, Any} = Dict{Symbol, Any}(:state => false, :target_R => nothing)

    # Numerical stability controls
    Limit_too_negative_Diffusion::Dict{Symbol, Any} = Dict{Symbol, Any}(
        :state => true,
        :limit_lower_bound_ratio => FT(-0.1)  # -0.1*n
    )

    # Current threshold for Ampere's equation
    Ampere_Itor_threshold::FT = FT(1.0)      # Current threshold for Ampere equation (Default: 1.0 A)
    # The coupled u∥–Ampère–circuit solve's outer iteration, as solve_timestep! calls it; see
    # `PicardSettings`. Set a field (`RP.flags.ampere_picard.max_iter = 40`) or the whole.
    ampere_picard::PicardSettings{FT} = PicardSettings{FT}()
end

"""
    validate_scheme_flags(flags) -> flags

Refuse [`TimeScheme`](@ref) choices that the rest of `flags` cannot support.

- **`decay = ExpRB` + `FullLinearResponse`**: `update_ue_para!` has no linear-response
  term to offer (see there).
- **`decay = ExpRB` + the Ampère routing conjunction**: that solver builds the same
  `u∥` equation with `θ = 1` fixed and `advance_timestep!` routes to it on a *runtime*
  condition, so the pairing would silently revert to backward Euler mid-run.
- **`decay = ExpRB` + `closed_surface_flow = SurfaceFluxConstraint()`**: the constrained `u∥`
  solve takes the constant `θ_imp.decay`, and it starts when closed surfaces form, mid-run.

Refusal is one-directional — nothing here narrows what already works. Called from
`initialize!`, because the conflicts are between independent fields and
`TimeSchemes`' own `setproperty!` cannot see them.
"""
function validate_scheme_flags(flags::SimulationFlags)
    # A policy a family cannot honour must fail, not fall back to the weaker one.
    if flags.scheme.decay === ExpRB && flags.exprb_eigenvalue === FullLinearResponse
        throw(
            ArgumentError(
                "exprb_eigenvalue = FullLinearResponse is not available for scheme.decay: " *
                    "update_ue_para! fits λ = −(ν_en_mom_tot + ν_en_iz_tot + ν_ei_eff), the " *
                    "stated rate, and nothing computes the −(mₑu∥²/e)·∂ν/∂Ē that " *
                    "completes it. Use exprb_eigenvalue = PartialLinearResponse, or " *
                    "scheme.decay = Theta."
            )
        )
    end

    # The FLAG half of the coupled route in `advance_timestep!`, mirrored term for term
    # rather than loosened, so no configuration that keeps reaching `update_ue_para!`
    # pays for this refusal. Its remaining gate — |I_tor| ≥ Ampere_Itor_threshold — is
    # runtime state and cannot be checked here, which is exactly why the pairing has to
    # be refused up front: the route opens partway through a run.
    if flags.scheme.decay === ExpRB && flags.Ampere && flags.E_para_induction &&
            flags.ud_evolve
        throw(
            ArgumentError(
                "scheme.decay = ExpRB is not available with Ampere = true, " *
                    "E_para_induction = true and ud_evolve = true: " *
                    "above Ampere_Itor_threshold that combination solves u∥ in the " *
                    "combined momentum–Ampère block, which takes the constant θ_imp.decay " *
                    "and would silently revert to the Theta scheme mid-run. Only update_ue_para! " *
                    "carries bern(z) today. Turn one of those flags off, or use " *
                    "scheme.decay = Theta."
            )
        )
    end
    if flags.scheme.decay === ExpRB && flags.closed_surface_flow isa SurfaceFluxConstraint
        throw(
            ArgumentError(
                "scheme.decay = ExpRB is not available with closed_surface_flow = " *
                    "SurfaceFluxConstraint(): its constrained u∥ solve takes the constant " *
                    "θ_imp.decay, and it starts when closed surfaces form, partway through a " *
                    "run. Use scheme.decay = Theta, or closed_surface_flow = FreeParallelFlow()."
            )
        )
    end
    return flags
end

"""
    NodeState{FT<:AbstractFloat}

Contains information about the grid nodes in relation to the wall.

# Fields
- `rid`: Radial index of each node
- `zid`: Vertical index of each node
- `nid`: Linear index of each node
- `state`: Node state (-1: outside, 0: boundary, 1: inside)
- `in_wall_nids`: Linear indices of nodes inside wall
- `out_wall_nids`: Linear indices of nodes outside wall
- `on_wall_nids`: Linear indices of nodes on the wall
"""
mutable struct NodeState{FT <: AbstractFloat}
    rid::Matrix{Int}          # Radial index of each node
    zid::Matrix{Int}          # Vertical index of each node
    nid::Matrix{Int}      # Linear index of each node
    state::Matrix{FT}         # Node state (-1: outside, 0: boundary, 1: inside)
    in_wall_nids::Vector{Int}  # Linear indices of nodes inside wall
    out_wall_nids::Vector{Int} # Linear indices of nodes outside wall
    on_wall_nids::Vector{Int}  # Linear indices of nodes on the wall
    on_out_wall_nids::Vector{Int}  # Linear indices of nodes on & out the wall

    # Neighbor information for each node (including itself)
    ngh_in_wall_nids::Matrix{Vector{Int}}      # All neighboring in-wall nodes for each node
    ngh_normal_in_wall_nids::Matrix{Vector{Int}}  # Neighboring in-wall nodes in cardinal directions
    ngh_on_wall_nids::Matrix{Vector{Int}}      # Neighboring on-wall nodes for each node

    # Classification based on proximity to wall
    inWall_but_nearWall_nids::Vector{Int}  # In-wall nodes near the wall boundary
    inWall_deepInWall_nids::Vector{Int}    # In-wall nodes deep inside (away from boundary)

    # Constructor
    function NodeState{FT}(NR::Int, NZ::Int) where {FT <: AbstractFloat}
        rid = zeros(Int, NR, NZ)
        zid = zeros(Int, NR, NZ)
        nid = zeros(Int, NR, NZ)
        state = fill(NaN, NR, NZ)

        # Initialize neighbor information matrices
        ngh_in_wall_nids = Matrix{Vector{Int}}(undef, NR, NZ)
        ngh_normal_in_wall_nids = Matrix{Vector{Int}}(undef, NR, NZ)
        ngh_on_wall_nids = Matrix{Vector{Int}}(undef, NR, NZ)

        # Initialize all vectors to empty
        for i in 1:NR, j in 1:NZ
            ngh_in_wall_nids[i, j] = Int[]
            ngh_normal_in_wall_nids[i, j] = Int[]
            ngh_on_wall_nids[i, j] = Int[]
        end

        return new{FT}(
            rid, zid, nid, state, Int[], Int[], Int[], Int[],
            ngh_in_wall_nids, ngh_normal_in_wall_nids, ngh_on_wall_nids, Int[], Int[]
        )
    end

    # Convenience constructor
    function NodeState(NR::Int, NZ::Int)
        return NodeState{Float64}(NR, NZ)
    end
end


"""
    GridGeometry{FT<:AbstractFloat}

Contains the geometric properties of the computational grid.

# Fields
- `NR`: Number of radial grid points
- `NZ`: Number of vertical grid points
- `R1D`: 1D array of radial grid coordinates
- `Z1D`: 1D array of vertical grid coordinates
- `R2D`: 2D array of radial grid coordinates
- `Z2D`: 2D array of vertical grid coordinates
- `dR`: Radial grid spacing
- `dZ`: Vertical grid spacing
- `Jacob`: Jacobian determinant at grid points
- `inv_Jacob`: Inverse of Jacobian determinant
- `inVol2D`: Volume of each grid cell
- `BDY_idx`: Indices of boundary points
- `nodes`: Node information
"""
mutable struct GridGeometry{FT <: AbstractFloat}
    # Grid dimensions
    NR::Int                  # Number of radial grid points
    NZ::Int                  # Number of vertical grid points

    # Grid coordinates
    R1D::Vector{FT}          # 1D radial coordinates
    Z1D::Vector{FT}          # 1D vertical coordinates
    R2D::Matrix{FT}          # 2D radial coordinates
    Z2D::Matrix{FT}          # 2D vertical coordinates

    # Grid metrics
    dR::FT                   # Radial grid spacing
    dZ::FT                   # Vertical grid spacing
    Jacob::Matrix{FT}        # Jacobian determinant
    inv_Jacob::Matrix{FT}    # Inverse of Jacobian determinant
    inVol2D::Matrix{FT}      # Volume of each grid cell

    # Boundary indices
    BDY_idx::Vector{Int}     # Indices of boundary points

    # Green's function tables
    Green_inWall2bdy::Matrix{FT} # Green's function from in-wall nodes to boundary nodes

    # Node information
    nodes::NodeState{FT}     # Information about grid nodes

    cell_state::Matrix{Int}  # 1: inside fitted wall, -1: outside fitted wall
    device_inVolume::FT      # Total volume inside fitted wall

    # Constructor with dimensions
    function GridGeometry{FT}(NR::Int, NZ::Int) where {FT <: AbstractFloat}
        # Pre-allocate arrays
        R1D = Vector{FT}(undef, NR)
        Z1D = Vector{FT}(undef, NZ)
        R2D = zeros(FT, NR, NZ)
        Z2D = zeros(FT, NR, NZ)
        Jacob = zeros(FT, NR, NZ)
        inv_Jacob = zeros(FT, NR, NZ)
        inVol2D = zeros(FT, NR, NZ)
        BDY_idx = Int[]
        nodes = NodeState{FT}(NR, NZ)
        cell_state = zeros(Int, NR, NZ)
        device_inVolume = FT(0.0)

        Green_inWall2bdy = zeros(0, 0) # Empty matrix for now
        return new{FT}(
            NR, NZ,
            R1D, Z1D, R2D, Z2D,
            FT(0.0), FT(0.0),
            Jacob, inv_Jacob, inVol2D,
            BDY_idx,
            Green_inWall2bdy,
            nodes, cell_state,
            device_inVolume
        )
    end

    # Convenience constructor
    function GridGeometry(NR::Int, NZ::Int)
        return GridGeometry{Float64}(NR, NZ)
    end
end

"""
    AbstractExternalField{FT<:AbstractFloat}

Abstract type for all external electromagnetic field sources.
Concrete implementations must provide methods to compute or interpolate field values at specified times.
"""
abstract type AbstractExternalField{FT <: AbstractFloat} end

"""
    RAPID{FT<:AbstractFloat}

The main simulation structure containing all simulation data including grid information,
physical fields, and simulation state.
"""
mutable struct RAPID{FT <: AbstractFloat}
    # Grid and wall geometry
    G::GridGeometry{FT}               # Grid geometry
    wall::WallGeometry{FT}            # Wall geometry data
    fitted_wall::WallGeometry{FT}     # Wall geometry fitted to the grid

    # External field source
    external_field::Union{Nothing, AbstractExternalField{FT}}  # External EM field source

    # Reaction rate coefficients
    eRRCs::AbstractSpeciesRRCs{FT}    # Electron reaction rate coefficients
    iRRCs::AbstractSpeciesRRCs{FT}    # H2 Ion reaction rate coefficients

    # Physical components
    config::SimulationConfig{FT}      # Simulation configuration
    flags::SimulationFlags{FT}        # Simulation flags
    plasma::PlasmaState{FT}           # Plasma state variables
    fields::Fields{FT}                # Field variables
    transport::Transport{FT}          # Transport coefficients
    operators::Operators{FT}          # Numerical operators

    # Time evolution
    step::Int                         # Current time step
    time_s::FT                        # Current time [s]
    t_start_s::FT                     # Start time [s]
    t_end_s::FT                       # End time [s]
    dt::FT                            # Time step [s]

    # Previous state and diagnostics
    prev_n::Matrix{FT}                # Previous density
    # Reaction event rates for the step in progress — the one place that says how
    # many ionizations happened, so electrons, ions and neutrals cannot disagree.
    reactions::ReactionState{FT}
    tElap::Dict{Symbol, Float64}      # Elapsed times
    diagnostics::Diagnostics{FT}   # Diagnostic data

    # Field-Line-Following analysis
    flf::FieldLineFollowingResult{FT}  # Results of field line following analysis
    closed_surface::ClosedSurfaceState{FT}  # the closed-surface flux constraint's basis, flux and ledger

    # File IO: snapshot files are opened, appended and closed on every write, so only
    # the paths are kept. initialize! moves a previous run's files at these paths aside.
    snap0D_path::String
    snap2D_path::String

    coil_system::CoilSystem{FT} # Placeholder for coil data, to be defined later

    vertical_field_control::VerticalFieldControlState{FT}  # the vertical-field control's coefficients and ledger

    species::Union{Nothing, SpeciesSystem}  # the species of `config.species` and their reactions; `nothing` without
    store_layout::SpeciesStoreLayout{FT}    # what the species store (`plasma.n_ions`, `n_gas`) holds, and where

    # Primary constructor - from config
    function RAPID{FT}(config::SimulationConfig{FT}) where {FT <: AbstractFloat}
        # Get grid dimensions
        if !isnothing(config.closures)   # deprecated name: remove with the field
            Base.depwarn("`closures` is deprecated, use `reaction_rate_closures`", :SimulationConfig; force = true)
            config.reaction_rate_closures = config.closures
        end
        NR, NZ = config.NR, config.NZ
        dims = (NR, NZ)

        # Initialize sub-components
        G = GridGeometry{FT}(NR, NZ)
        wall = WallGeometry{FT}()
        plasma = PlasmaState{FT}(dims)
        fields = Fields{FT}(dims)
        transport = Transport{FT}(dims; Dpara0 = config.Dpara0, Dperp0 = config.Dperp0)
        operators = Operators{FT}(dims)
        flags = SimulationFlags{FT}()

        # Initialize matrices
        prev_n = zeros(FT, dims)
        reactions = ReactionState{FT}(dims = dims)

        # Initialize empty containers
        eRRC = load_electron_RRCs(config.reaction_rate_closures)
        iRRC = load_H2_Ion_RRCs()
        tElap = Dict{Symbol, Float64}()

        # Empty: snapshot storage grows as snapshots are taken (see Diagnostics). A
        # constructor cannot know how many steps will run, and sizing on `t_end_s`
        # instead is what cost 1.5 GiB in 201b1f8.
        diagnostics = Diagnostics{FT}(G.NR, G.NZ)

        flf = FieldLineFollowingResult{FT}(NR, NZ)
        closed_surface = ClosedSurfaceState{FT}(NR, NZ)

        # abspath: Output_path defaults to the RELATIVE "./output" and a snapshot may be
        # written under a different working directory than the one active here.
        prefixName = joinpath(abspath(config.Output_path), config.Output_prefix)
        snap0D_path = prefixName * "snap0D.bp"
        snap2D_path = prefixName * "snap2D.bp"

        coil_system = CoilSystem{FT}()  # coil system placeholder
        coil_system.time_s = config.t_start_s  # Initialize time for coil system

        # Create and return new instance
        return new{FT}(
            G, wall, WallGeometry{FT}(),
            nothing,  # external_field
            eRRC, iRRC,
            config, flags, plasma, fields, transport, operators,
            0, config.t_start_s, config.t_start_s, config.t_end_s, config.dt,
            prev_n, reactions, tElap, diagnostics,
            flf, closed_surface,
            snap0D_path, snap2D_path,
            coil_system,
            VerticalFieldControlState{FT}(),
            nothing,  # species, assembled by initialize!
            default_store_layout(config.constants),
        )
    end
end

# Convenience constructors

"""
    RAPID{FT}(NR::Int, NZ::Int; kwargs...)

Create a RAPID instance with the specified grid dimensions.
"""
function RAPID{FT}(
        NR::Int, NZ::Int;
        t_start::FT = FT(0.0),
        t_end::FT = FT(1.0e-3),
        dt::FT = FT(1.0e-9),
        kwargs...
    ) where {FT <: AbstractFloat}
    # Create a default config with provided dimensions and time params
    config = SimulationConfig{FT}(;
        NR = NR,
        NZ = NZ,
        t_start_s = t_start,
        t_end_s = t_end,
        dt = dt,
        kwargs...
    )

    # Use the primary constructor
    return RAPID{FT}(config)
end

# Type-inferring constructor
RAPID(NR::Int, NZ::Int; kwargs...) = RAPID{Float64}(NR, NZ; kwargs...)
RAPID(config::SimulationConfig{FT}) where {FT <: AbstractFloat} = RAPID{FT}(config)

# Export types
export SimulationConfig, InputPaths, ManualSetup, WallGeometry, PlasmaState, Fields, Transport, Operators, SimulationFlags, ImplicitWeights, OuterSolvePolicy, AndersonOuterSolve, DirectOuterSolve, PicardSettings, RAPID, GridGeometry, NodeState
export TimeScheme, TimeSchemes, ForwardEuler, Theta, ExpRB, validate_scheme_flags,
    LinearResponseDepth, PartialLinearResponse, FullLinearResponse
