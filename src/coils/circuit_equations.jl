# Circuit equations and electromagnetic calculations for coil systems
using LinearAlgebra

# Export circuit matrix and mutual inductance functions
export calculate_mutual_inductance_matrix!, calculate_circuit_matrices!, update_coil_system_matrices!
export get_mutual_inductance, get_coil_coupling_matrix
export advance_LR_circuit_step!
export calculate_circuit_magnetic_energy, calculate_power_dissipation
export distribute_coil_currents_to_Jϕ!, distribute_coil_currents_to_Jϕ
export determine_coils_inside_grid!

# =============================================================================
# Mutual Inductance Matrix and Circuit Matrix Calculations
# =============================================================================

"""
    calculate_mutual_inductance_matrix!(csys::CoilSystem{FT}) where FT<:AbstractFloat

Calculate the mutual inductance matrix for all coils in the system.

This function ports the MATLAB calculation:
```matlab
obj.LM_matrix = 2*pi*obj.Cal_psi_by_Green_function(Rdest,Zdest,Rsrc,Zsrc,1);
for idx=1:obj.N
    obj.LM_matrix(idx,idx) = obj.self_L(idx);
end
```

# Arguments
- `csys::CoilSystem{FT}`: The coil system to update

# Side effects
- Updates `csys.mutual_inductance` matrix in-place
"""
function calculate_mutual_inductance_matrix!(csys::CoilSystem{FT}) where {FT <: AbstractFloat}
    N = csys.n_total
    if N == 0
        return nothing
    end

    # Extract coil positions
    R_positions = [coil.location.r for coil in csys.coils]
    Z_positions = [coil.location.z for coil in csys.coils]

    # Calculate mutual inductance using Green's function
    # Each element [i,j] is the flux at coil i due to unit current in coil j
    ψ_matrix = calculate_ψ_by_green_function(
        R_positions, Z_positions,
        R_positions, Z_positions, ones(FT, N)
    )

    # Convert to mutual inductance: LM = 2π * ψ
    csys.mutual_inductance = FT(2π) * ψ_matrix

    # Set diagonal elements to self-inductance values
    for i in 1:N
        csys.mutual_inductance[i, i] = csys.coils[i].self_inductance
    end

    return nothing
end


"""
    calculate_Green_tables!(csys::CoilSystem{FT}, G::GridGeometry{FT}) where FT<:AbstractFloat

Calculate Green's function tables for coil-(gridboundary) and grid-coil interactions.

This function computes the Green's function values and derivatives needed for electromagnetic
calculations between coils and the computational grid/boundary.

# Arguments
- `csys::CoilSystem{FT}`: Coil system containing coil locations and parameters
- `G::GridGeometry{FT}`: Grid geometry with R, Z coordinates and boundary indices

# Returns
- `csys`: Modified coil system with populated Green's function tables

# Side Effects
Updates the following fields in `csys`:
- `Green_coils2bdy`: Green's function from coils to boundary points
- `Green_grid2coils`: Green's function from grid points to coils
- `dGreen_dRg_grid2coils`: R-derivative of Green's function (grid to coils)
- `dGreen_dZg_grid2coils`: Z-derivative of Green's function (grid to coils)
"""
function calculate_Green_tables!(csys::CoilSystem{FT}, G::GridGeometry{FT}) where {FT <: AbstractFloat}

    if csys.n_total == 0
        return csys
    end

    coils_R = [coil.location.r for coil in csys.coils]
    coils_Z = [coil.location.z for coil in csys.coils]

    BDY_R = G.R2D[G.BDY_idx]
    BDY_Z = G.Z2D[G.BDY_idx]

    csys.Green_coils2bdy = calculate_ψ_by_green_function(
        BDY_R, BDY_Z,
        coils_R, coils_Z,
        one(FT)
    )

    # `vec`, not a view: a Vector sharing the matrix's memory, the argument type of the call above,
    # so the Green's function compiles once
    (csys.Green_grid2coils, derivatives) = calculate_ψ_by_green_function(
        coils_R, coils_Z,
        vec(G.R2D), vec(G.Z2D),
        one(FT);
        compute_derivatives = true
    )

    csys.dGreen_dRg_grid2coils = derivatives.dψ_dRsrc
    csys.dGreen_dZg_grid2coils = derivatives.dψ_dZsrc

    return csys
end


"""
    calculate_circuit_matrices!(csys::CoilSystem{FT}) where FT<:AbstractFloat

Calculate the circuit matrices A_LR_circuit and inv_A_LR_circuit for time-stepping.

This function ports the MATLAB calculation (there θ = 1):
```matlab
obj.A_LR_circuit = obj.LM_matrix + diag(input_dt*obj.res_R(:));
obj.inv_A_LR_circuit = inv(obj.A_LR_circuit);
```

The circuits are the θ-scheme, θ = `csys.θimp` on the resistive term:

    (M + θ Δt R) Iⁿ⁺¹ = M Iⁿ − (1 − θ) Δt R Iⁿ + Δt V(tⁿ + Δt/2) − (plasma flux term),

and A_LR_circuit = M + θ Δt R. The solvers set `csys.Δt` and `csys.θimp` (from
`flags.θ_imp.circuit`) and rebuild these whenever either changes.

# Arguments
- `csys::CoilSystem{FT}`: The coil system to update

# Side effects
- Updates `csys.A_LR_circuit` and `csys.inv_A_LR_circuit` matrices in-place

# Notes
- Mutual inductance matrix must be calculated first using `calculate_mutual_inductance_matrix!`
"""
function calculate_circuit_matrices!(csys::CoilSystem{FT}) where {FT <: AbstractFloat}
    N = csys.n_total
    if N == 0
        return nothing
    end

    if isempty(csys.mutual_inductance)
        calculate_mutual_inductance_matrix!(csys)
    end

    # Start with the mutual inductance matrix
    csys.A_LR_circuit = copy(csys.mutual_inductance)

    # Add resistance terms to diagonal: A = Inductance + θimp*Δt*Resistive
    for i in 1:N
        csys.A_LR_circuit[i, i] += csys.θimp * csys.Δt * csys.coils[i].resistance
    end

    # Calculate inverse matrix for efficient solving
    csys.inv_A_LR_circuit = inv(csys.A_LR_circuit)

    return nothing
end

"""
    update_coil_system_matrices!(csys::CoilSystem{FT}) where FT<:AbstractFloat

Update all system matrices: mutual inductance, circuit matrices.

This is a convenience function that calls both:
1. `calculate_mutual_inductance_matrix!`
2. `calculate_circuit_matrices!`

# Arguments
- `csys::CoilSystem{FT}`: The coil system to update

# Notes
- Call this function whenever coils are added/removed or when time step changes
- For efficiency, only call `calculate_circuit_matrices!` if only dt changes
"""
function update_coil_system_matrices!(csys::CoilSystem{FT}) where {FT <: AbstractFloat}
    calculate_mutual_inductance_matrix!(csys)
    calculate_circuit_matrices!(csys)
    return nothing
end

"""
    get_mutual_inductance(csys::CoilSystem{FT}, i::Int, j::Int) where FT<:AbstractFloat

Get mutual inductance between coil i and coil j.

# Arguments
- `csys::CoilSystem{FT}`: The coil system
- `i::Int`: Index of first coil
- `j::Int`: Index of second coil

# Returns
- `FT`: Mutual inductance value [H]
"""
function get_mutual_inductance(csys::CoilSystem{FT}, i::Int, j::Int) where {FT <: AbstractFloat}
    @assert 1 <= i <= csys.n_total "Coil index i out of range"
    @assert 1 <= j <= csys.n_total "Coil index j out of range"
    return csys.mutual_inductance[i, j]
end

"""
    get_coil_coupling_matrix(csys::CoilSystem{FT}) where FT<:AbstractFloat

Return the full mutual inductance matrix as a copy.

# Returns
- `Matrix{FT}`: Copy of the mutual inductance matrix [H]
"""
function get_coil_coupling_matrix(csys::CoilSystem{FT}) where {FT <: AbstractFloat}
    return copy(csys.mutual_inductance)
end

# =============================================================================
# Current Distribution Functions
# =============================================================================

"""
    distribute_coil_currents_to_Jϕ!(
        Jϕ::Matrix{FT},
        csys::CoilSystem{FT},
        grid::GridGeometry{FT};
        coil_mask::Union{Nothing, Vector{Bool}} = nothing,
        currents::Union{Nothing, Vector{FT}} = nothing
    ) where FT

Distribute coil currents to toroidal current density on the 2D grid using bilinear interpolation.

This function distributes point coil currents to the 2D grid using bilinear interpolation,
which spreads each coil's current to the four surrounding grid nodes based on their distances.

# Arguments
- `Jϕ::Matrix{FT}`: Pre-allocated matrix for toroidal current density [A/m²] (modified in-place)
- `csys::CoilSystem{FT}`: Coil system containing coil positions
- `grid::GridGeometry{FT}`: Grid geometry containing grid spacing and coordinates
- `coil_mask::Union{Nothing, Vector{Bool}}`: Optional mask specifying which coils to include
- `currents::Union{Nothing, Vector{FT}}`: Optional external currents. If nothing, uses csys.coils[i].current

# Notes
- Only processes coils that are inside the grid domain
- Current density units are [A/m²]

"""
function distribute_coil_currents_to_Jϕ!(
        Jϕ::Matrix{FT},
        csys::CoilSystem{FT},
        grid::GridGeometry{FT};
        coil_mask::Union{Nothing, Vector{Bool}} = nothing,
        currents::Union{Nothing, Vector{FT}} = nothing
    ) where {FT <: AbstractFloat}

    @assert size(Jϕ) == (grid.NR, grid.NZ) "Jϕ matrix size must match grid dimensions"
    if currents !== nothing
        @assert length(currents) == csys.n_total "Number of currents must match number of coils"
    end

    # Clear the output matrix
    fill!(Jϕ, zero(FT))

    # Determine which coils to process
    if coil_mask === nothing
        # Use all coils that are inside the domain
        coil_indices = csys.inside_domain_indices
    else
        @assert length(coil_mask) == csys.n_total "Coil mask length must match number of coils"
        # Use only masked coils that are also inside domain
        coil_indices = [i for i in csys.inside_domain_indices if coil_mask[i]]
    end

    # Early return if no coils to process
    if isempty(coil_indices)
        return Jϕ
    end

    # Pre-compute grid parameters for efficiency
    inv_dR = one(FT) / grid.dR
    inv_dZ = one(FT) / grid.dZ
    inv_dA = inv_dR * inv_dZ  # Inverse cell area

    R_min = grid.R1D[1]
    Z_min = grid.Z1D[1]

    # Process each coil
    for coil_idx in coil_indices
        coil = csys.coils[coil_idx]
        # Use external currents if provided, otherwise use coil's current
        current = currents === nothing ? coil.current : currents[coil_idx]

        # Skip a zero current; any other deposits its share, so the source is linear in it
        iszero(current) && continue

        # Find grid cell indices (1-based)
        # floor(...) + 1 converts from 0-based to 1-based indexing
        # Ensure indices are within bounds
        rid = clamp(floor(Int, (coil.location.r - R_min) * inv_dR) + 1, 1, grid.NR - 1)
        zid = clamp(floor(Int, (coil.location.z - Z_min) * inv_dZ) + 1, 1, grid.NZ - 1)

        # Calculate fractional positions within the cell
        mr = (coil.location.r - grid.R1D[rid]) * inv_dR
        mz = (coil.location.z - grid.Z1D[zid]) * inv_dZ

        # Distribute current to 4 corner nodes using bilinear interpolation
        # Bottom-left node [rid, zid]
        Jϕ[rid, zid] += (one(FT) - mr) * (one(FT) - mz) * current * inv_dA
        # Bottom-right node [rid+1, zid]
        Jϕ[rid + 1, zid] += mr * (one(FT) - mz) * current * inv_dA
        # Top-left node [rid, zid+1]
        Jϕ[rid, zid + 1] += (one(FT) - mr) * mz * current * inv_dA
        # Top-right node [rid+1, zid+1]
        Jϕ[rid + 1, zid + 1] += mr * mz * current * inv_dA
    end

    return Jϕ
end

"""
    distribute_coil_currents_to_Jϕ(
        csys::CoilSystem{FT},
        grid::GridGeometry{FT};
        coil_mask::Union{Nothing, Vector{Bool}} = nothing,
        currents::Union{Nothing, Vector{FT}} = nothing
    ) where FT

Distribute coil currents to toroidal current density (allocating version).

This is a convenience wrapper that allocates the output matrix and calls the in-place version.

# Arguments
- `csys::CoilSystem{FT}`: Coil system containing coil positions
- `grid::GridGeometry{FT}`: Grid geometry containing grid spacing and coordinates
- `coil_mask::Union{Nothing, Vector{Bool}}`: Optional mask specifying which coils to include
- `currents::Union{Nothing, Vector{FT}}`: Optional external currents. If nothing, uses csys.coils[i].current

# Returns
- `Matrix{FT}`: Toroidal current density distribution [A/m²]
"""
function distribute_coil_currents_to_Jϕ(
        csys::CoilSystem{FT},
        grid::GridGeometry{FT};
        coil_mask::Union{Nothing, Vector{Bool}} = nothing,
        currents::Union{Nothing, Vector{FT}} = nothing
    ) where {FT <: AbstractFloat}

    Jϕ = zeros(FT, grid.NR, grid.NZ)
    distribute_coil_currents_to_Jϕ!(Jϕ, csys, grid; coil_mask, currents)
    return Jϕ
end

"""
    determine_coils_inside_grid!(csys::CoilSystem{FT}, grid::GridGeometry{FT}) where FT

Update the `inside_domain_indices` field of the coil system based on grid boundaries.

This function determines which coils are positioned within the computational grid
and updates the coil system's `inside_domain_indices` field.

# Arguments
- `csys::CoilSystem{FT}`: Coil system to update (modified in-place)
- `grid::GridGeometry{FT}`: Grid geometry defining the grid boundaries

# Notes
- A coil is considered inside if: R_min ≤ R ≤ R_max and Z_min ≤ Z ≤ Z_max
- Coils exactly on the boundary are considered inside
- This function modifies the coil system in-place
"""
function determine_coils_inside_grid!(csys::CoilSystem{FT}, grid::GridGeometry{FT}) where {FT <: AbstractFloat}
    # Clear existing indices
    empty!(csys.inside_domain_indices)

    # Grid boundaries
    R_min = grid.R1D[1]
    R_max = grid.R1D[end]
    Z_min = grid.Z1D[1]
    Z_max = grid.Z1D[end]

    # Check each coil
    for (i, coil) in enumerate(csys.coils)
        if R_min ≤ coil.location.r ≤ R_max && Z_min ≤ coil.location.z ≤ Z_max
            push!(csys.inside_domain_indices, i)
        end
    end

    return csys
end

# =============================================================================
# Circuit Equation Time Evolution Solvers
# =============================================================================

"""
    advance_LR_circuit_step!(csys::CoilSystem{FT}, t::FT) where FT

Advance one time step of the circuit equation without plasma contribution, the θ-scheme of
[`calculate_circuit_matrices!`](@ref) with θ = `csys.θimp`.

This function implements the MATLAB circuit equation (there θ = 1):
```matlab
circuit_rhs = obj.coils.LM_matrix*obj.coils.I + obj.dt*obj.coils.LV_presc;
new_coil_I_k = obj.coils.inv_A_LR_circuit*circuit_rhs;
```

# Arguments
- `csys::CoilSystem{FT}`: The coil system with current state
- `t::FT`: Current time for evaluating time-dependent voltages

# Side effects
- Updates the current field of all coils in the system
- Sets the coils' clock to `t + Δt`, the end of the step taken

# Notes
- Assumes circuit matrices (A_LR_circuit, inv_A_LR_circuit) are already computed
- Does not include plasma contributions (simplified circuit equation)
"""
function advance_LR_circuit_step!(csys::CoilSystem{FT}, t::FT = csys.time_s) where {FT <: AbstractFloat}
    if csys.n_total == 0
        return nothing
    end

    # Get current voltages at (t + 0.5 * csys.Δt)
    voltages = get_all_voltages_at_time(csys, t + 0.5 * csys.Δt)

    # Get current state
    currents = get_all_currents(csys)
    resistances = get_all_resistances(csys)

    # Circuit equation: (L + θ R dt) * I_new = L * I_old + dt * (V_applied - (1-θ) * R * I_old)
    circuit_rhs = csys.mutual_inductance * currents .+ csys.Δt * (voltages - (one(FT) - csys.θimp) * resistances .* currents)

    # Solve for new currents
    new_currents = csys.inv_A_LR_circuit * circuit_rhs

    # Update coil currents
    set_all_currents!(csys, new_currents)

    csys.time_s = t + csys.Δt
    return nothing
end


"""
    advance_LR_circuit_step!(csys, G, Jϕ, t = csys.time_s; plasma = true)

One θ-step of the coil circuits with the plasma's flux, θ = `csys.θimp` (`flags.θ_imp.circuit`):

    (M + θ Δt R) Iⁿ⁺¹ = M Iⁿ − (1 − θ) Δt R Iⁿ + Δt V(t + Δt/2) − 2π [ψ_pla(r_c; Jϕ) − ψ_pla,c],

with ψ_pla,c the flux each coil used last (`Coil.ψ_pla`), which this then sets to
ψ_pla(r_c; Jϕ), and the coils' clock to t + Δt. Used when the coupled solve does not run.
`plasma = false` (below the Ampère gate) leaves the plasma term out and only moves ψ_pla,c
to ψ_pla(r_c; Jϕ).
"""
function advance_LR_circuit_step!(
        csys::CoilSystem{FT}, G::GridGeometry{FT}, Jϕ::AbstractMatrix{FT}, t::FT = csys.time_s;
        plasma::Bool = true,
    ) where {FT <: AbstractFloat}
    if csys.n_total == 0
        return nothing
    end
    ψ_now = plasma_flux_at_coils(csys, G, Jϕ)
    circuit_rhs = calculate_LR_circuit_rhs_by_coils(csys, t)
    if plasma
        circuit_rhs .-= 2π .* (ψ_now .- init_unset_coil_plasma_flux!(csys, G, Jϕ))
    end
    set_all_currents!(csys, csys.inv_A_LR_circuit * circuit_rhs)
    csys.coils.ψ_pla = ψ_now
    csys.time_s = t + csys.Δt
    return nothing
end


function calculate_LR_circuit_rhs_by_coils(csys::CoilSystem{FT}, t::FT = csys.time_s) where {FT <: AbstractFloat}
    if csys.n_total == 0
        return nothing
    end

    # Get current voltages at time (t + 0.5 * csys.Δt)
    voltages = get_all_voltages_at_time(csys, t + 0.5 * csys.Δt)

    # Get current state
    currents = get_all_currents(csys)
    resistances = get_all_resistances(csys)

    # Right-hand side of LR circuit equation:
    # L * I_old + dt * (V_applied - (1-θimp) * R * I)
    return csys.mutual_inductance * currents .+ csys.Δt * (voltages - (one(FT) - csys.θimp) * resistances .* currents)
end

"""
    plasma_flux_at_coils(csys, G, Jϕ)

The plasma's flux at each coil, ψ_pla(r_c) = Σ_g G(r_c; r_g) Jϕ_g dA [Wb/rad].
"""
function plasma_flux_at_coils(csys::CoilSystem{FT}, G::GridGeometry{FT}, Jϕ::AbstractMatrix{FT}) where {FT <: AbstractFloat}
    return (csys.Green_grid2coils * vec(Jϕ)) .* (G.dR * G.dZ)
end

"""
    coil_plasma_flux_memory(csys, G, Jϕ)

The coils' `ψ_pla`, with the plasma flux of `Jϕ` for every coil whose `ψ_pla` is unset
(`NaN`). Writes nothing; [`init_unset_coil_plasma_flux!`](@ref) stores it.
"""
function coil_plasma_flux_memory(csys::CoilSystem{FT}, G::GridGeometry{FT}, Jϕ::AbstractMatrix{FT}) where {FT <: AbstractFloat}
    ψ = csys.coils.ψ_pla   # a new vector
    unset = isnan.(ψ)
    any(unset) && (ψ[unset] .= plasma_flux_at_coils(csys, G, Jϕ)[unset])
    return ψ
end

"""
    init_unset_coil_plasma_flux!(csys, G, Jϕ)

Give every coil whose `ψ_pla` is unset (`NaN`) the plasma flux of `Jϕ`, and return the
coils' `ψ_pla`. A coil starts accounting from the plasma current it first meets: at a run's
first step, or at the first update after it was added.
"""
function init_unset_coil_plasma_flux!(csys::CoilSystem{FT}, G::GridGeometry{FT}, Jϕ::AbstractMatrix{FT}) where {FT <: AbstractFloat}
    ψ = coil_plasma_flux_memory(csys, G, Jϕ)
    csys.coils.ψ_pla = ψ
    return ψ
end


"""
    calculate_circuit_magnetic_energy(csys::CoilSystem{FT}) where FT

Calculate the total magnetic energy stored in the circuit.

Energy = 0.5 * I^T * L * I

# Arguments
- `csys::CoilSystem{FT}`: The coil system

# Returns
- `FT`: Total magnetic energy [J]
"""
function calculate_circuit_magnetic_energy(csys::CoilSystem{FT}) where {FT <: AbstractFloat}
    if csys.n_total == 0
        return zero(FT)
    end

    currents = get_all_currents(csys)
    return FT(0.5) * dot(currents, csys.mutual_inductance * currents)
end

"""
    calculate_power_dissipation(csys::CoilSystem{FT}) where FT

Calculate the instantaneous power dissipation in all resistances.

Power = I^T * R * I

# Arguments
- `csys::CoilSystem{FT}`: The coil system

# Returns
- `FT`: Total power dissipation [W]
"""
function calculate_power_dissipation(csys::CoilSystem{FT}) where {FT <: AbstractFloat}
    if csys.n_total == 0
        return zero(FT)
    end

    currents = get_all_currents(csys)
    resistances = [coil.resistance for coil in csys.coils]

    return sum(currents .^ 2 .* resistances)
end
