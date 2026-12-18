"""
Initialization functions for RAPID2D simulations.
"""

"""
    validate_config!(config::SimulationConfig{FT}) where {FT<:AbstractFloat}

Validates that all required parameters in the configuration are properly set.
Throws an error if any required parameter is missing or has an invalid value.

# Arguments
- `config::SimulationConfig{FT}`: The simulation configuration to validate

# Raises
- `ArgumentError`: If any required parameter is missing or invalid
"""
function validate_config!(config::SimulationConfig{FT}) where {FT <: AbstractFloat}
    missing_params = String[]

    # Check required physical parameters
    if isnothing(config.prefilled_gas_pressure)
        push!(missing_params, "prefilled_gas_pressure")
    end

    if isnothing(config.R0B0)
        push!(missing_params, "R0B0")
    end

    # Check grid parameters if manual configuration
    if config.device_Name == "manual"
        # # For manual setup, we need R_min, R_max, Z_min, Z_max
        # if isnothing(config.R_min)
        #     push!(missing_params, "R_min")
        # end
    end

    # Raise error if any required parameters are missing
    if !isempty(missing_params)
        error_msg = "Missing required configuration parameters: $(join(missing_params, ", ")). " *
            "Please set these parameters before creating the RAPID object."
        throw(ArgumentError(error_msg))
    end

    # Additional validation for parameter values
    if !isnothing(config.prefilled_gas_pressure) && config.prefilled_gas_pressure < 0
        throw(ArgumentError("prefilled_gas_pressure must be non-negative"))
    end

    # f_sat, the saturation ceiling as a share of E₀: at or below zero the charge sheets' mean field would
    # vanish or turn negative
    saturation_fraction = config.charge_sheet_saturation_fraction
    (isfinite(saturation_fraction) && saturation_fraction > 0) ||
        throw(ArgumentError("charge_sheet_saturation_fraction = $saturation_fraction; it must be finite and positive"))

    if !isnothing(config.R_min) && !isnothing(config.R_max) && config.R_min >= config.R_max
        throw(ArgumentError("R_min must be less than R_max"))
    end

    if !isnothing(config.Z_min) && !isnothing(config.Z_max) && config.Z_min >= config.Z_max
        throw(ArgumentError("Z_min must be less than Z_max"))
    end

    normalize_snapshot_intervals!(config)

    return nothing
end

"""
    normalize_snapshot_intervals!(config::SimulationConfig{FT}) where {FT<:AbstractFloat}

Round `snap0D_Δt_s` and `snap2D_Δt_s` to the nearest multiple of `dt`; reject either below `dt`.

`is_snap*_time` is only evaluated at multiples of `dt`, so a non-integer interval has
sample times that fall between steps and vanish: at `dt = 1 µs`, `Δt = 2.5 µs` records at
5 and 10 µs but not 2.5 or 7.5. The interval is also the DENOMINATOR of the source/loss
rates in `measure_snap0D!`, so a mismatch is wrong physics, not just sparse sampling.

Below `dt` is an error, not a clamp — recording more often than the solver steps has no
reading, and it is what preallocated 1.5 GiB in a 500-step run (201b1f8).

`isapprox`, not `==`: `9e-8` is three times `3e-8`, but the round trip lands on
`8.999999999999999e-8` and an exact test would perturb the value it is protecting.
"""
function normalize_snapshot_intervals!(config::SimulationConfig{FT}) where {FT <: AbstractFloat}
    config.dt > 0 || throw(ArgumentError("dt must be positive, got $(config.dt)"))

    for fld in (:snap0D_Δt_s, :snap2D_Δt_s)
        Δt = getfield(config, fld)

        if Δt < config.dt
            throw(
                ArgumentError(
                    "$fld = $Δt s is below dt = $(config.dt) s. Snapshots cannot be recorded " *
                        "more often than the simulation steps; set $fld to at least dt."
                )
            )
        end

        snapped = round(Δt / config.dt) * config.dt
        if !isapprox(snapped, Δt; rtol = 1.0e-9)
            @warn "$fld is not an integer multiple of dt; snapshots at the in-between " *
                "times would be silently dropped. Snapping to the nearest multiple." fld original = Δt dt = config.dt adjusted = snapped
            setfield!(config, fld, FT(snapped))
        end
    end

    return config
end

# Export the function
export validate_config!

"""
    initialize!(RP::RAPID{FT}) where {FT<:AbstractFloat}

Initialize all components of the RAPID simulation.
"""
function initialize!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    # Reset the global timer for fresh timing measurements
    reset_timer!(RAPID_TIMER)

    # Validate configuration parameters first
    validate_config!(RP.config)

    # Refuse time-scheme choices the rest of the flags cannot support, before any
    # state is built — a scheme whose weight the chosen solver route would ignore
    # should fail here, not silently revert mid-run.
    validate_scheme_flags(RP.flags)

    # Initialize time tracking
    RP.tElap = Dict{Symbol, Float64}(
        :Main => 0.0,
        :diffu => 0.0,
        :convec => 0.0,
        :src => 0.0,
        :ud_update => 0.0,
        :Te_update => 0.0,
        :Ti_update => 0.0,
        :Ampere => 0.0,
        :snap1D => 0.0,
        :snap2D => 0.0,
        :write_output_file => 0.0,
        :Cal_FLF => 0.0,
        :n_H2_update => 0.0
    )

    # Set up fields based on device, or from the field file when one is given
    if RP.config.device_Name == "manual" && isempty(RP.config.inputs.field)
        set_RZ_B_E_manually!(RP)
    else
        set_RZ_B_E_from_file!(RP)
    end

    # Set up grid and wall information
    setup_grid_state_and_volumes_with_wall!(RP)

    # Initialize reaction rate coefficients
    initialize_RRCs!(RP)

    # update E,B fields
    update_prescribed_fields!(RP)
    combine_field_sources!(RP)

    # Measure field-line geometry BEFORE transport is first built: an unmeasured `flf`
    # reads as zero length and would cap D∥ at zero everywhere on step 0. The step-1
    # refresh in `run_simulation!` answers a different question ("has the field moved").
    # No mixing integrand here: the plasma it reads is set below; the step loop's first refresh
    # passes it (`sheet_mixing_integrand`), and until then the amplitude takes the uncapped line average.
    # The mean field's policy reads the poloidal field alone, so its integrand goes with this following.
    flf_analysis_field_lines_rz_plane!(RP; second_integrand = mean_sheet_line_integrand(RP))
    update_closed_surface_basis!(RP)

    # Operators first: they depend on the grid alone, and the transport refresh at the end of
    # `initialize_plasma_and_transport!` writes the electron in-wall operators into them.
    initialize_operators!(RP)

    # Initialize plasma and transport
    initialize_plasma_and_transport!(RP)

    initialize_diagnostics!(RP)
    initialize_snapshots_IO!(RP)
    initialize_species!(RP)

    initialize_coil_system!(RP)
    refuse_unsupported_vertical_field_control(RP)

    # Set initial time
    RP.time_s = RP.t_start_s
    RP.step = 0

    output_prefix = joinpath(RP.config.Output_path, RP.config.Output_prefix)
    write_to_adiosBP!(output_prefix * "config.bp", RP.config)
    write_to_adiosBP!(output_prefix * "grid.bp", RP.G)
    write_to_adiosBP!(output_prefix * "wall.bp", RP.wall)       # the wall polygon, for plots

    return RP
end

"""
    initialize_physical_fields!(RP::RAPID{FT}) where {FT<:AbstractFloat}

Initialize all physical field variables.
"""
function initialize_plasma_and_transport!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    # Create properly sized field objects
    RP.plasma = PlasmaState{FT}(RP.G.NR, RP.G.NZ)
    RP.store_layout = default_store_layout(RP.config.constants)   # what the fresh plasma's store holds
    # RP.fields = Fields{FT}(RP.G.NR, RP.G.NZ)
    RP.transport = Transport{FT}(RP.G.NR, RP.G.NZ)
    # The wall faces are geometry: built once here, on the object every wall-aware operator
    # and ledger of the run reads them from.
    RP.transport.wall_faces = wall_faces(RP.G)

    # Set base diffusivities
    RP.transport.Dpara0 = FT(RP.config.Dpara0)
    RP.transport.Dperp0 = FT(RP.config.Dperp0)

    # Initialize transport coefficients
    RP.transport.Dpara .= RP.transport.Dpara0 * ones(FT, RP.G.NR, RP.G.NZ)
    RP.transport.Dperp .= RP.transport.Dperp0 * ones(FT, RP.G.NR, RP.G.NZ)

    # H₂⁺ is the only ion species the reaction set produces, but the machinery
    # behind it is written for a list: appending H⁺ or Cᶻ⁺ here is what adds them
    # to the transport solve. The species list, if any, is assembled later
    # (`initialize_species!`), which lays the species store out for it.
    RP.species = nothing
    set_ion_species!(RP, [default_ion_record(FT, RP.config.constants)])

    # Set initial gas density
    RP.plasma.n_H2_gas .= RP.config.prefilled_gas_pressure ./
        (RP.plasma.T_gas_eV * RP.config.ee) .*
        ones(FT, RP.G.NR, RP.G.NZ)

    # No gas → atomic collision rates are identically zero, so skip those routines entirely
    # (they would also divide E_para by n_gas=0). Static case only; a cell depleting to 0
    # while prefilled_gas_pressure > 0 is caught per-cell by the guard in get_electron_RRC.
    if iszero(RP.config.prefilled_gas_pressure) && RP.flags.Atomic_Collision
        @info "No neutral gas (prefilled_gas_pressure = 0): disabling Atomic_Collision " *
            "(electron/ion–neutral collision rates are identically zero)."
        RP.flags.Atomic_Collision = false
    end

    # TODO: need to set plasma quantities outside? instead of here?
    # Initialize density and temperature
    initialize_density!(RP)
    initialize_temperature!(RP)

    # Initialize velocities
    initialize_velocities!(RP)

    # Update Coulomb collision parameters
    update_coulomb_collision_parameters!(RP)

    # the space charge's weights, read by the transport; the charge sheets' field waits for a
    # step's end
    update_space_charge_weights!(RP)
    update_transport_quantities!(RP)

    return RP
end

"""
    initialize_operators!(RP::RAPID{FT}) where {FT<:AbstractFloat}

Initialize the numerical operators for the simulation.
"""
function initialize_operators!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    # Create properly sized operators object
    RP.operators = Operators{FT}(RP.G.NR, RP.G.NZ)

    # The electron in-wall operators and the LHS buffer, allocated once on the wall pattern;
    # every later update writes values only.
    pattern = build_wall_pattern(RP.G)
    RP.operators.A_LHS = pattern
    RP.operators.A_conv_e = similar(pattern)
    RP.operators.A_diffu_e = similar(pattern)
    RP.operators.A_adv_e = similar(pattern)
    RP.operators.A_visc_drift_e = similar(pattern)
    RP.operators.A_cond_excess_e = similar(pattern)
    RP.operators.A_u = similar(pattern)
    # the ions' carriage buffers, on the same pattern
    car = RP.operators.ion_carriage
    car.A_conv = similar(pattern)
    car.M_rho, car.A_adv_rho = similar(pattern), similar(pattern)
    car.M_n, car.A_adv_n = similar(pattern), similar(pattern)

    # Construct basic differntial operators
    RP.operators.∂R = construct_∂R_operator(RP.G)
    RP.operators.𝐽⁻¹∂R_𝐽 = construct_𝐽⁻¹∂R_𝐽_operator(RP.G)
    RP.operators.∂Z = construct_∂Z_operator(RP.G)

    # Initialize specific operators based on flags
    if RP.flags.Ampere
        RP.operators.ΔGS = construct_ΔGS_operator(RP.G)

        # Calculate Green's function for boundaries if needed
        Rsrc = RP.G.R2D[RP.G.nodes.in_wall_nids]
        Zsrc = RP.G.Z2D[RP.G.nodes.in_wall_nids]
        Rdest = RP.G.R2D[RP.G.BDY_idx]
        Zdest = RP.G.Z2D[RP.G.BDY_idx]

        # Placeholder for the Green's function calculation
        RP.G.Green_inWall2bdy = calculate_ψ_by_green_function(Rdest, Zdest, Rsrc, Zsrc, one(FT))
    end

    return RP
end

"""
    set_wall_geometry_from_config!(RP)

The wall outline `RP.wall` on the grid `RP.G`, whichever way the fields were set, first match
wins: `config.wall_R`/`wall_Z`; the wall file `config.inputs.wall`; the device's
`<device_Name>_First_Wall.dat` for a named device; else a box `config.manual.wall_margin_cells`
cells inside the domain. The outline only: the in-wall node states and volumes follow in
`setup_grid_state_and_volumes_with_wall!`. The choice is reported with `@info`.
"""
function set_wall_geometry_from_config!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    cfg, G = RP.config, RP.G
    path = ""
    if !isempty(cfg.wall_R) && !isempty(cfg.wall_Z)
        RP.wall = WallGeometry{FT}(cfg.wall_R, cfg.wall_Z)
        source = "Wall from config.wall_R/wall_Z"
    elseif !isempty(cfg.inputs.wall) || cfg.device_Name != "manual"
        path = wall_file_path(cfg)
        read_device_wall_data!(RP, path)
        source = isempty(cfg.inputs.wall) ? "Wall from the device file" : "Wall from inputs.wall"
    else
        m = cfg.manual.wall_margin_cells
        R_lo, R_hi = G.R1D[1] + m * G.dR, G.R1D[end] - m * G.dR
        Z_lo, Z_hi = G.Z1D[1] + m * G.dZ, G.Z1D[end] - m * G.dZ
        RP.wall = WallGeometry{FT}([R_lo, R_hi, R_hi, R_lo, R_lo], [Z_lo, Z_lo, Z_hi, Z_hi, Z_lo])
        source = "Wall from a default box $m cells inside the domain (config.manual; no wall given)"
    end
    # the outline is stored closed, its first point repeated at the end
    n_points = length(RP.wall.R) - 1
    @info "$source: $n_points points" * (isempty(path) ? "" : ", $path") R = extrema(RP.wall.R) Z = extrema(RP.wall.Z)
    return RP
end

"""
    set_RZ_B_E_manually!(RP::RAPID{FT}) where {FT<:AbstractFloat}

The analytic fields of `config.manual` (a [`ManualSetup`](@ref)): its domain, unless the
config sets `R_min`/`R_max`/`Z_min`/`Z_max`, a uniform poloidal field, the toroidal field
`R0B0/R`, and a toroidal E falling as 1/R. The values used are reported with `@info`.
"""
function set_RZ_B_E_manually!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    # Set grid dimensions
    NR = RP.G.NR > 0 ? RP.G.NR : 50  # Default if not already set
    NZ = RP.G.NZ > 0 ? RP.G.NZ : 100 # Default if not already set

    # The domain: R_min/R_max/Z_min/Z_max if set, else config.manual
    manual = RP.config.manual
    R_min, R_max = something(RP.config.R_min, manual.R[1]), something(RP.config.R_max, manual.R[2])
    Z_min, Z_max = something(RP.config.Z_min, manual.Z[1]), something(RP.config.Z_max, manual.Z[2])

    RP.G = initialize_grid_geometry(NR, NZ, (R_min, R_max), (Z_min, Z_max))
    @info "External field from the manual setup (config.manual)" R = (R_min, R_max) Z = (Z_min, Z_max) BR = manual.BR BZ = manual.BZ Eϕ = manual.Eϕ
    set_wall_geometry_from_config!(RP)

    # Initialize fields if not already created
    if !isdefined(RP, :fields) || isnothing(RP.fields)
        RP.fields = Fields{FT}(NR, NZ)
    end

    RP.fields.R0B0 = RP.config.R0B0

    # Create fields: a uniform poloidal field from config.manual
    RP.fields.Bϕ = RP.fields.R0B0 ./ RP.G.R2D
    RP.fields.BR = fill(manual.BR, NR, NZ)
    RP.fields.BZ = fill(manual.BZ, NR, NZ)

    # Compute derived field quantities
    RP.fields.Bpol = sqrt.(RP.fields.BR .^ 2 .+ RP.fields.BZ .^ 2)
    RP.fields.Btot = sqrt.(RP.fields.BR .^ 2 .+ RP.fields.BZ .^ 2 .+ RP.fields.Bϕ .^ 2)

    # Unit vectors for the fields
    RP.fields.bR = RP.fields.BR ./ RP.fields.Btot
    RP.fields.bZ = RP.fields.BZ ./ RP.fields.Btot
    RP.fields.bϕ = RP.fields.Bϕ ./ RP.fields.Btot

    # Electric field
    Eϕ = manual.Eϕ * mean(RP.G.R1D) ./ RP.G.R2D  # config.manual.Eϕ at the mean R
    RP.fields.Eϕ_presc = Eϕ
    RP.fields.LV_presc = Eϕ .* (2 * π * RP.G.R2D)

    # Parallel component of E
    RP.fields.Eϕ_para_presc = Eϕ .* (RP.fields.Bϕ ./ RP.fields.Btot)

    # Initialize other field components
    RP.fields.BR_presc = copy(RP.fields.BR)
    RP.fields.BZ_presc = copy(RP.fields.BZ)
    # The flux of the uniform poloidal field (per radian): B_Z = (1/R)∂ψ/∂R gives B_Z R²/2. A
    # uniform B_R has no flux function in axisymmetry (∇·B = B_R/R ≠ 0); −B_R R Z reproduces B_R
    # and adds −B_R Z/R to B_Z. Contour tracing follows this ψ.
    RP.fields.ψ_presc = @. manual.BZ * RP.G.R2D^2 / 2 - manual.BR * RP.G.R2D * RP.G.Z2D

    # the prescribed parallel field is the whole parallel field initially
    RP.fields.E_para_tot = copy(RP.fields.Eϕ_para_presc)


    return RP
end

"""
    set_RZ_B_E_from_file!(RP::RAPID{FT}, dir_path::String) where {FT<:AbstractFloat}

Set up electromagnetic fields from external files.
This function loads field data from the specified path and initializes the simulation grid.
"""
function set_RZ_B_E_from_file!(RP::RAPID{FT}, dir_path::String = "") where {FT <: AbstractFloat}

    source = "the given path"
    if isempty(dir_path)
        from_inputs = !isempty(RP.config.inputs.field)
        dir_path = from_inputs ? RP.config.inputs.field :
            joinpath(RP.config.Input_path, RP.config.device_Name, RP.config.shot_Name)
        source = from_inputs ? "inputs.field" : "Input_path/device_Name/shot_Name"
    end


    RP.fields.R0B0 = RP.config.R0B0

    # Load external field data
    load_external_field_data!(
        RP, dir_path;
        r_num = RP.config.NR,
        r_min = RP.config.R_min,
        r_max = RP.config.R_max,
        z_num = RP.config.NZ,
        z_min = RP.config.Z_min,
        z_max = RP.config.Z_max
    )

    # Set grid dimensions from the loaded data
    NR = RP.external_field.R_NUM
    R_min = RP.external_field.R_MIN
    R_max = RP.external_field.R_MAX

    NZ = RP.external_field.Z_NUM
    Z_min = RP.external_field.Z_MIN
    Z_max = RP.external_field.Z_MAX

    RP.G = initialize_grid_geometry(NR, NZ, (R_min, R_max), (Z_min, Z_max))
    n_slices = length(RP.external_field.time_s)
    kind = n_slices == 1 ? "static (1 slice)" : "time series ($n_slices slices)"
    @info "External field from $source: $kind, $dir_path" R = (R_min, R_max) Z = (Z_min, Z_max)
    set_wall_geometry_from_config!(RP)

    return RP
end

"""
    load_electron_RRCs(closures = (KineticClosure(), MaxwellianClosure())) -> Electron_RRCs

The package's electron tables, with the electron–H₂ collisions in the first of `closures` they
exist in.
"""
function load_electron_RRCs(closures::Tuple = (KineticClosure(), MaxwellianClosure()))
    i = findfirst(c -> c isa ElectronTableClosure, closures)
    isnothing(i) && throw(
        ArgumentError("none of the closures $closures has electron–H₂ tables: give `KineticClosure()` or `MaxwellianClosure()`")
    )
    RRC_data_dir = joinpath(dirname(@__DIR__), "RRC_data")
    eRRCs_EoverP_Erg_file = joinpath(RRC_data_dir, "eRRCs_EoverP_Erg.h5")
    eRRCs_T_ud_file = joinpath(RRC_data_dir, "eRRCs_T_ud.h5")
    return Electron_RRCs(eRRCs_EoverP_Erg_file, eRRCs_T_ud_file, closures[i])
end

function load_H2_Ion_RRCs()
    RRC_data_dir = joinpath(dirname(@__DIR__), "RRC_data")
    iRRCs_T_ud_file = joinpath(RRC_data_dir, "iRRCs_T_ud.h5")
    iRRCs = H2_Ion_RRCs(iRRCs_T_ud_file)
    return iRRCs
end

function initialize_RRCs!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    RP.eRRCs = load_electron_RRCs(RP.config.reaction_rate_closures)
    RP.iRRCs = load_H2_Ion_RRCs()
    return RP
end

function setup_grid_state_and_volumes_with_wall!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    # Determine boundary indices
    NR = RP.G.NR
    NZ = RP.G.NZ

    # Determine wall indices using is_inside_wall with WallGeometry object
    in_Wall_state = is_inside_wall(RP.G.R2D, RP.G.Z2D, RP.wall)

    # Fill in node information using the NodeState struct
    nodes = RP.G.nodes

    # Find linear indices of points outside and inside the wall
    nodes.in_wall_nids = findall(in_Wall_state[:])
    nodes.out_wall_nids = findall(.!in_Wall_state[:])

    # Fill in node indices information
    for j in 1:NZ
        for i in 1:NR
            nodes.rid[i, j] = i
            nodes.zid[i, j] = j
            nodes.nid[i, j] = LinearIndices((NR, NZ))[i, j]
        end
    end

    # Mark node state (-1 for outside, +1 for inside)
    nodes.state[nodes.out_wall_nids] .= -1
    nodes.state[nodes.in_wall_nids] .= 1


    # Find nodes on the wall (boundary nodes)
    nodes.on_wall_nids = Int[]
    for k in 1:length(nodes.out_wall_nids)
        nid = nodes.out_wall_nids[k]
        rid = nodes.rid[nid]
        zid = nodes.zid[nid]

        # Define neighborhood indices, making sure they are within bounds
        ngh_rids = max(1, rid - 1):min(NR, rid + 1)
        ngh_zids = max(1, zid - 1):min(NZ, zid + 1)

        # Check if this outside point has any inside neighbors
        # If sum is greater than -N (where N is number of neighbors), some neighbors are inside
        if sum(nodes.state[ngh_rids, ngh_zids]) > -length(ngh_rids) * length(ngh_zids)
            push!(nodes.on_wall_nids, nid)
        end
    end

    # Mark on-wall nodes with state = 0
    nodes.state[nodes.on_wall_nids] .= 0

    # NOTE: Update out_wall_nids to exclude on-wall nodes
    nodes.out_wall_nids = sort(setdiff(nodes.out_wall_nids, nodes.on_wall_nids))

    # union on_wall and out_wall nodes
    # This ensures we have a complete set of nodes that are either on the wall or outside it
    nodes.on_out_wall_nids = sort(union(nodes.on_wall_nids, nodes.out_wall_nids))

    # Find and store neighboring node information for on-wall nodes
    for zid in 1:NZ, rid in 1:NR
        # Define neighborhood indices (3x3 grid around current node)
        ngh_rids = max(1, rid - 1):min(NR, rid + 1)
        ngh_zids = max(1, zid - 1):min(NZ, zid + 1)

        # Initialize neighbor lists for this node
        nodes.ngh_normal_in_wall_nids[rid, zid] = Int[]
        nodes.ngh_in_wall_nids[rid, zid] = Int[]

        # Find all neighboring in-wall nodes (state == 1)
        for i in ngh_rids, j in ngh_zids
            if nodes.state[i, j] == 1
                push!(nodes.ngh_in_wall_nids[rid, zid], nodes.nid[i, j])
            end
        end

        # Find neighboring in-wall nodes in cardinal directions (normal neighbors)
        # Horizontal neighbors (same Z, different R)
        j = zid
        for i in ngh_rids
            if nodes.state[i, j] == 1
                push!(nodes.ngh_normal_in_wall_nids[rid, zid], nodes.nid[i, j])
            end
        end

        # Vertical neighbors (same R, different Z)
        i = rid
        for j in ngh_zids
            if nodes.state[i, j] == 1
                push!(nodes.ngh_normal_in_wall_nids[rid, zid], nodes.nid[i, j])
            end
        end
    end

    # Find and store neighboring on-wall nodes for in-wall nodes
    for zid in 1:NZ, rid in 1:NR
        ngh_rids = max(1, rid - 1):min(NR, rid + 1)
        ngh_zids = max(1, zid - 1):min(NZ, zid + 1)

        # Initialize neighbor list for this node
        nodes.ngh_on_wall_nids[rid, zid] = Int[]

        # Find all neighboring on-wall nodes (state == 0)
        for j in ngh_zids, i in ngh_rids
            if nodes.state[i, j] == 0
                push!(nodes.ngh_on_wall_nids[rid, zid], nodes.nid[i, j])
            end
        end
    end

    # Classify in-wall nodes based on proximity to wall boundary
    nodes.inWall_but_nearWall_nids = Int[]
    for k in 1:length(nodes.in_wall_nids)
        nid = nodes.in_wall_nids[k]
        rid = nodes.rid[nid]
        zid = nodes.zid[nid]

        # If this in-wall node has neighboring on-wall nodes, it's near the wall
        if length(nodes.ngh_on_wall_nids[rid, zid]) > 0
            push!(nodes.inWall_but_nearWall_nids, nid)
        end
    end

    # Deep in-wall nodes are those that are not near the wall
    nodes.inWall_deepInWall_nids = setdiff(nodes.in_wall_nids, nodes.inWall_but_nearWall_nids)

    # Ensure we have on-wall nodes before proceeding
    if !isempty(nodes.on_wall_nids)
        # Select first on_wall node as starting point
        ini_nid = nodes.on_wall_nids[1]
        ini_rid = nodes.rid[ini_nid]
        ini_zid = nodes.zid[ini_nid]

        # Find path of 0-valued nodes (on-wall nodes) starting from initial point
        # This traces the wall along grid points that lie on the actual boundary
        path = trace_zero_contour(nodes.state, (rid = ini_rid, zid = ini_zid))

        # Extract R and Z coordinates for the fitted wall
        fitted_wall_R = Vector{FT}(undef, length(path) + 1)
        fitted_wall_Z = Vector{FT}(undef, length(path) + 1)

        # Map each path point to its actual spatial coordinates
        for (i, node) in pairs(path)
            fitted_wall_R[i] = RP.G.R2D[node.rid, node.zid]
            fitted_wall_Z[i] = RP.G.Z2D[node.rid, node.zid]
        end

        # Close the path by adding the first point at the end
        fitted_wall_R[end] = fitted_wall_R[1]
        fitted_wall_Z[end] = fitted_wall_Z[1]

        # Create the fitted wall geometry that aligns perfectly with grid points
        RP.fitted_wall = WallGeometry{FT}(fitted_wall_R, fitted_wall_Z)
    end

    # Calculate cell state using the fitted wall
    cell_centers_R = RP.G.R2D .+ 0.5 * RP.G.dR
    cell_centers_Z = RP.G.Z2D .+ 0.5 * RP.G.dZ

    # Initialize cell state (1 for inside wall, -1 for outside)
    RP.G.cell_state = fill(-1, NR, NZ)

    # Use fitted wall coordinates to determine cell states
    for i in 1:NR
        for j in 1:NZ
            if is_inside_wall(cell_centers_R[i, j], cell_centers_Z[i, j], RP.fitted_wall)
                RP.G.cell_state[i, j] = 1
            end
        end
    end

    # Calculate inVol2D - volume elements inside the wall
    RP.G.inVol2D = 2π .* RP.G.Jacob .* RP.G.dR .* RP.G.dZ

    # Set volume to zero for cells outside the wall
    RP.G.inVol2D[nodes.out_wall_nids] .= zero(FT)

    # Adjust volume for cells on the wall boundary
    for nid in nodes.on_wall_nids
        rid = nodes.rid[nid]
        zid = nodes.zid[nid]

        # Define 2x2 cell region around the boundary node
        rr = max(1, rid - 1):rid
        zz = max(1, zid - 1):zid

        # Calculate fraction of cell inside the wall (similar to MATLAB's sum(...,'all')/4)
        frac = sum(RP.G.cell_state[rr, zz] .== 1) / 4
        RP.G.inVol2D[rid, zid] = frac * RP.G.inVol2D[rid, zid]
    end

    # Calculate total device volume
    RP.G.device_inVolume = sum(RP.G.inVol2D)

    return RP
end

function initialize_density!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    # Set small initial seed density inside and on wall
    RP.plasma.ne .= FT(1.0e6)
    # RP.plasma.ne[RP.G.nodes.in_wall_nids] .= FT(1.0e6)
    RP.plasma.ne[RP.G.nodes.on_out_wall_nids] .= zero(FT)

    # Ion density matches electron for now
    RP.plasma.ni .= copy(RP.plasma.ne)
    update_charge_states!(RP)

    return RP
end

function initialize_temperature!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    # Set initial electron temperature
    RP.plasma.Te_eV .= RP.config.constants.room_T_eV * ones(FT, RP.G.NR, RP.G.NZ)
    RP.plasma.Ti_eV .= RP.config.constants.room_T_eV * ones(FT, RP.G.NR, RP.G.NZ)
    return RP
end

function initialize_velocities!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    # Set initial velocities to zero
    RP.plasma.ue_para = zeros(FT, RP.G.NR, RP.G.NZ)
    RP.plasma.ui_para = zeros(FT, RP.G.NR, RP.G.NZ)

    # Initialize vector components
    @. RP.plasma.ueR = RP.plasma.ue_para * RP.fields.bR
    @. RP.plasma.ueZ = RP.plasma.ue_para * RP.fields.bZ
    @. RP.plasma.ueϕ = RP.plasma.ue_para * RP.fields.bϕ

    @. RP.plasma.uiR = RP.plasma.ui_para * RP.fields.bR
    @. RP.plasma.uiZ = RP.plasma.ui_para * RP.fields.bZ
    @. RP.plasma.uiϕ = RP.plasma.ui_para * RP.fields.bϕ

    return RP
end


function initialize_diagnostics!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    # Fresh and empty — this DISCARDS any snapshots already recorded.
    RP.diagnostics = Diagnostics{FT}(RP.G.NR, RP.G.NZ)
    return RP
end

function initialize_snapshots_IO!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    prefixName = joinpath(abspath(RP.config.Output_path), RP.config.Output_prefix)
    RP.snap0D_path = prefixName * "snap0D.bp"
    RP.snap2D_path = prefixName * "snap2D.bp"
    # ADIOS2 creates the .bp directory itself, not its parents.
    mkpath(dirname(RP.snap0D_path))
    # Start the files over now, not at the first write: a run that dies before its first
    # snapshot must not leave the previous run's files behind under its own name. They
    # are moved aside under their last-write time, never deleted, so a rerun with the
    # same path and prefix costs nothing but disk. Every write from here on appends,
    # creating the file if it is not there.
    moved = archive_snapshot_files(RP.snap0D_path, RP.snap2D_path)
    isempty(moved) || @info "Previous snapshot files moved aside" moved
    return RP
end

"""
    initialize_species!(RP) -> RP

Assemble `config.species` into `RP.species` ([`assemble_species_system`](@ref)) and write the
assembly report next to the snapshots, `<prefix>species.txt`; its warnings go to the log too.
Without a species list `RP.species` is `nothing`. Throws when the list leaves out an ion species
the transport moves, or has it at another mass (another isotope).
"""
function initialize_species!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    config = RP.config
    if isnothing(config.species)
        RP.species = nothing
        build_species_store!(RP)
        return RP
    end
    sys = assemble_species_system(
        config.species, config.hydrogen, config.constants, RP.eRRCs, RP.iRRCs;
        closures = config.reaction_rate_closures, processes = config.processes, rates = config.rates,
    )
    RP.species = sys
    # the step moves its species as the list has them (masses, labels, isotope), and the store
    # is laid out for the list
    reg = sys.registry
    if isempty(RP.transport.ion_species)      # not declared yet (initialize! declares H₂⁺ first)
        build_species_store!(RP)
    else
        set_ion_species!(RP, map(sp -> listed_ion(reg, sp), RP.transport.ion_species))
    end
    path = joinpath(abspath(config.Output_path), config.Output_prefix) * "species.txt"
    mkpath(dirname(path))
    write(path, species_report(sys))
    @info "Species: $(length(reg.ions)) ions, $(length(reg.neutrals)) neutrals, " *
        "$(length(sys.reactions)) reactions, $(length(sys.collisions)) collisions" report = path
    foreach(w -> @warn("Species: $w"), sys.report.warnings)
    return RP
end

# With a list the transport moves its species as the list has them: each one in the list, the
# list's record exactly (its mass and label, in the run's isotope). Without a list the transport's
# H₂⁺ keeps `constants.mi`, 2 × 1.00797 u, which the list's 2mₚ + mₑ would change by 4e-4.
function check_transport_species(reg::SpeciesRegistry, transport_species)
    for sp in transport_species
        listed = listed_ion(reg, sp)
        listed === sp || throw(
            ArgumentError(
                "the step moves $(sp.label) at $(sp.mass) kg, and config.species has $(listed.label) at " *
                    "$(listed.mass) kg: with a list the transport takes its species as the list has them"
            )
        )
    end
    return nothing
end

# The list's record of the ion `sp` the step moves, found by its key
function listed_ion(reg::SpeciesRegistry, sp::IonRecord)
    col = get(reg.ion_column, sp.key, nothing)
    isnothing(col) && throw(ArgumentError("the step moves $(sp.label), which config.species leaves out"))
    return reg.ions[col]
end

"""
    ion_ion_coulomb_log(n, T_eV, Z, μ, n′, T′_eV, Z′, μ′)
    ion_ion_coulomb_log(n, T_eV, Z, μ)

Mixed ion–ion Coulomb logarithm, NRL Plasma Formulary 2023 p.34(c):

```
λ_ii' = 23 − ln[ (Z Z' (μ+μ') / (μ T' + μ' T)) · (n Z²/T + n' Z'²/T')^(1/2) ]
```

Densities are **SI (m⁻³)** and converted internally; NRL states the formula in
cm⁻³. Temperatures are eV and `μ = m/m_p`.

The one-species method is the self-collision case `i = i′`, which reduces to
`23 − ln(√2 Z³ √n[cm⁻³] T^(−3/2))`. That is the logarithm belonging in the NRL
p.28 self-collision rate `ν_i ∝ Z⁴ μ^(−1/2) n λ T^(−3/2)` — **not** the
electron–ion logarithm, which carries `Te` where this carries `Ti`.

Two guards, both load-bearing rather than cosmetic:

  * the result is floored at 1. The raw expression goes NEGATIVE for cold dense
    plasma (`n = 1e21`, `Ti = 0.026 eV` gives −0.09), and a negative logarithm
    makes `ν_ii` negative — an anti-collision, which does not degrade a run so
    much as invert it. Below `λ ≈ 1` the impact-parameter ratio is `≈ e` and the
    Coulomb-log expansion has no meaning anyway.
  * a non-finite result falls back to 10, matching the convention already used
    for `lnΛ`. `n = 0` sends the argument to 0 and the logarithm to `+Inf`; the
    value is irrelevant there because `ν ∝ n λ` vanishes regardless.
"""
function ion_ion_coulomb_log(
        n::Real, T_eV::Real, Z::Real, μ::Real,
        n′::Real, T′_eV::Real, Z′::Real, μ′::Real
    )
    FT = float(promote_type(typeof(n), typeof(T_eV), typeof(Z), typeof(μ)))
    # A continuity solve is free to hand back n ≤ 0, and a temperature equation to
    # land microscopically below zero; neither may reach `sqrt` or a division.
    nc = max(FT(n) * FT(1.0e-6), zero(FT))
    nc′ = max(FT(n′) * FT(1.0e-6), zero(FT))
    T = max(FT(T_eV), eps(FT))
    T′ = max(FT(T′_eV), eps(FT))

    arg = (Z * Z′ * (μ + μ′) / (μ * T′ + μ′ * T)) * sqrt(nc * Z^2 / T + nc′ * Z′^2 / T′)
    λ = FT(23) - log(arg)
    return isfinite(λ) ? max(λ, one(FT)) : FT(10)
end

ion_ion_coulomb_log(n::Real, T_eV::Real, Z::Real, μ::Real) =
    ion_ion_coulomb_log(n, T_eV, Z, μ, n, T_eV, Z, μ)

function update_coulomb_collision_parameters!(RP::RAPID{FT}) where {FT <: AbstractFloat}
    # NRL formula for Coulomb logarithm
    # Note that NRL uses cgs units for density and eV for temperature

    pla = RP.plasma

    # Constants needed for calculation
    @unpack me, mp, ee, eps0 = RP.config.constants

    # The ions as one mixture, node by node (`update_charge_states!`): electrons scatter on
    # Σ zₛ² nₛ and see the composition charge `Zeff`, and `ν_ii` is the self-collision rate of
    # the mixture's mean ion (mean mass `mi_mean`, mean squared charge, density Σ nₛ), the
    # reference `ion_transport_channels` scales every species' Coulomb channel from. With one
    # species these are its charge state, mass and density, as NRL's p.28 rates and p.34
    # logarithms carry them.
    update_charge_states!(RP)
    Z2_mean = ion_mean!(similar(pla.ni), RP, (z, m) -> z^2)
    μ = @. pla.mi_mean / mp  # ion mass / proton mass

    # Calculate temperature ratio threshold
    Ti_mass_ratio = @. pla.Ti_eV * (me / pla.mi_mean)

    # Create index masks for different temperature regimes
    idx1 = @. (pla.Te_eV < Ti_mass_ratio)  # very low Te case
    idx2 = @. (!idx1 & (pla.Te_eV > 10 * pla.Zeff^2))  # normal Te case
    idx3 = @. (!idx1 & !idx2)  # low Te case

    # Calculate Coulomb logarithm based on different regimes
    # Very low Te case
    # max(0, ·) on every sqrt below. The `!isreal` guard a few lines down shows the
    # intent was for a bad density to fall through to the base value — but `sqrt` of
    # a negative Float64 THROWS rather than returning NaN or a Complex, so the guard
    # could never fire. A continuity solve is free to land at n = -1e-55, and that
    # took down a whole run.
    # (one species' Z² √nᵢ is Z·√(Z² nᵢ): the charge scattered on, times the screening density)
    @. pla.lnΛ[idx1] = 16.0 - log(
        sqrt(max(zero(FT), pla.Z2ni_tot[idx1] * 1.0e-6)) *
            (pla.Ti_eV[idx1])^(-1.5) *
            pla.Zeff[idx1] * μ[idx1]
    )

    # Normal Te case (Te_eV > 10*Zeff^2)
    @. pla.lnΛ[idx2] = 24.0 - log(
        sqrt(max(zero(FT), pla.ne[idx2] * 1.0e-6)) /
            pla.Te_eV[idx2]
    )

    # Low Te case
    @. pla.lnΛ[idx3] = 23.0 - log(
        sqrt(max(zero(FT), pla.ne[idx3] * 1.0e-6)) *
            pla.Zeff[idx3] *
            (pla.Te_eV[idx3])^(-1.5)
    )

    # Handle non-finite values (NaN, Inf) or non-real values
    not_valid = @. !isfinite(pla.lnΛ) | !isreal(pla.lnΛ)
    @. pla.lnΛ[not_valid] = FT(10.0)  # base value
    # Floored at 1, as the ion–ion logarithm (`ion_ion_coulomb_log`): the expression goes negative for
    # cold dense plasma (nₑ = 5e17 m⁻³ at Tₑ = 1 meV gives −0.8), and a negative ν_ei turns the friction
    # into a cooling and the e–i exchange into a runaway from equilibrium.
    @. pla.lnΛ = max(pla.lnΛ, one(FT))

    # Update collision frequency
    # ν_ei = n_e e^4 lnΛ / (4π ε_0^2 m_e^0.5 (kT_e)^1.5)
    # √2 e⁴/(12 π^{3/2} ε₀² √mₑ) from the run's constants: the literal it replaced (1.863033936542749e-40) was
    # computed with e = 1.602e-19 and sat 4.3e-4 below it
    ν_factor_Maxwellian = sqrt(FT(2)) * ee^4 / (12 * FT(π)^FT(1.5) * eps0^2 * sqrt(me))
    @. pla.ν_ei = ν_factor_Maxwellian * pla.Z2ni_tot *
        pla.lnΛ * (ee * pla.Te_eV)^(-1.5)

    # Another way (NRL formula):
    # @. pla.ν_ei = 2.91e-6 * pla.ne*1e-6 *pla.lnΛ * pla.Te_eV^(-1.5)

    # The ion-ion rate gets its OWN logarithm (NRL p.34c). Everything above this
    # line is an electron-ion quantity and keeps `lnΛ`; `ν_ii` is not, and reusing
    # the electron form put `Te` where `Ti` belongs — a factor (Te/Ti)^(3/2)
    # inside a log, worth tens of percent whenever the electrons run hot. Every
    # per-species ion diffusivity is scaled from this one rate
    # (`ion_transport_channels`), so the error propagated to all of them.
    pla.lnΛ_ii .= ion_ion_coulomb_log.(pla.ni_tot, pla.Ti_eV, sqrt.(Z2_mean), μ)
    @. pla.ν_ii = 4.8e-8 * Z2_mean^2 * (pla.mi_mean / mp)^(-0.5) * pla.ni_tot * 1.0e-6 * pla.lnΛ_ii * pla.Ti_eV^(-1.5)

    # # From lecture note (CH2_Fundamentals) of Prof. Hong
    # τ_ei = @.  (6.0 * sqrt(3.0)*π * eps0^2/ ee^4) * (sqrt(me)* (ee*pla.Te_eV)^(1.5)) / (pla.Zeff^4 * pla.ni * pla.lnΛ)
    # τ_ii = @.  (3.0 * sqrt(6.0)*π * eps0^2/ ee^4) * (sqrt(mi)* (ee*pla.Ti_eV)^(1.5)) / (pla.Zeff^4 * pla.ni * pla.lnΛ)


    # Handle non-finite values
    @. pla.ν_ei[!isfinite(pla.ν_ei)] = zero(FT)
    @. pla.ν_ii[!isfinite(pla.ν_ii)] = zero(FT)


    # Spitzer resistivity is a single-fluid closure, so it takes the composition
    # Zeff = Σ zₛ² nₛ / Σ zₛ nₛ.
    Zeff = pla.Zeff
    @. pla.sptz_fac = (1 + 1.198 * Zeff + 0.222 * Zeff^2) / (1 + 2.966 * Zeff + 0.753 * Zeff^2)
    # Set Spitzer factor to 0.51 for Zeff=1
    pla.sptz_fac[Zeff .== 1] .= FT(0.510469472194728)

    if RP.flags.Spitzer_Resistivity
        @. pla.ν_ei_eff = pla.sptz_fac * pla.ν_ei
    else
        @. pla.ν_ei_eff = pla.ν_ei
    end

    return RP
end

export initialize!
