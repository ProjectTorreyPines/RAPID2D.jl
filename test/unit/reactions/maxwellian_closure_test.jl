# The electron–H₂ rates in the Maxwellian closure: the (T, u_d) table, how a run chooses it, and
# the momentum coefficient's two weightings.

@testsnippet MaxwellianClosureFixtures begin
    using RAPID2D: KineticClosure, MaxwellianClosure, Electron_RRCs, RRC_EoverP_Erg, RRC_T_ud,
        load_electron_RRCs, get_electron_RRC, update_RRCs!, update_rate_jacobian!

    const IMPACT_SURFACES = (
        :K_iz, :K_diss_iz, :K_exc, :K_diss_exc, :K_mom, :K_mom_by_ela, :K_mom_by_exc, :K_mom_by_diss_exc,
        :K_mom_by_iz, :K_mom_by_diss_iz, :Kerg_ela, :Kerg_exc, :Kerg_diss_exc, :Kerg_tot,
    )
    const MOMENTUM_SURFACES = (
        :K_mom, :K_mom_by_ela, :K_mom_by_exc, :K_mom_by_diss_exc, :K_mom_by_iz, :K_mom_by_diss_iz,
    )

    # A small box of uniform plasma with the given closures, at E/p = 300 V/(m·Pa); Tₑ and u∥ off
    # the table's nodes
    function closure_RAPID(closures::Tuple = (KineticClosure(), MaxwellianClosure()); dt = 1.0e-8, t_end_s = 1.0e-6)
        config = SimulationConfig{Float64}(;
            manual = RAPID2D.ManualSetup{Float64}(R = (0.99, 1.01), Z = (-0.01, 0.01), BR = 0.0, BZ = 0.0, Eϕ = 1.5),
            NR = 8, NZ = 8, R0B0 = 1.0, prefilled_gas_pressure = 5.0e-3, dt, t_end_s,
            snap0D_Δt_s = 1.0, snap2D_Δt_s = 1.0, Output_path = mktempdir(; cleanup = false),
            reaction_rate_closures = closures,
        )
        RP = RAPID{Float64}(config)
        RP.flags.Atomic_Collision = true
        RP.flags.src = true
        initialize!(RP)
        RP.plasma.Te_eV .= 13.7
        RP.plasma.ue_para .= -1.234e6
        return RP
    end
end

@testitem "Maxwellian table: its surfaces, and the totals are the sums of their parts" begin
    using RAPID2D.HDF5

    d = h5open(joinpath(pkgdir(RAPID2D), "RRC_data", "eRRCs_T_ud.h5")) do f
        @test read_attribute(f, "axis_order") == "T_eV,ud_para"
        Dict(k => read(f, k) for k in keys(f))
    end
    dims = (length(d["T_eV"]), length(d["ud_para"]))
    parts = ("ela", "exc", "diss_exc", "iz", "diss_iz")
    surfaces = (
        "K_iz", "K_diss_iz", "K_exc", "K_diss_exc", "L_ela", "L_exc", "L_diss_exc", "L_tot",
        "K_mom", ("K_mom_by_$p" for p in parts)...,
        "K_mom_unweighted", ("K_mom_unweighted_by_$p" for p in parts)...,
        "Halpha", "Recomb_H2Ion", "Recomb_H3Ion",
    )
    @test issetequal(keys(d), ("T_eV", "ud_para", surfaces...))
    for k in surfaces
        @test size(d[k]) == dims
        @test all(x -> isfinite(x) && x >= 0, d[k])
    end

    @test d["K_mom"] ≈ sum(d["K_mom_by_$p"] for p in parts) rtol = 1.0e-14
    @test d["K_mom_unweighted"] ≈ sum(d["K_mom_unweighted_by_$p"] for p in parts) rtol = 1.0e-14
    e = 1.602176634e-19
    @test d["L_tot"] ≈ (@. d["L_ela"] + d["L_exc"] + d["L_diss_exc"] + e * (15.426 * d["K_iz"] + 35.0 * d["K_diss_iz"])) rtol = 1.0e-12

    # Ionization needs 15.4 eV: nothing from a cold gas of electrons at rest, and a fast cold
    # beam above the threshold ionizes whatever its temperature.
    T, u = d["T_eV"], d["ud_para"]
    @test all(iszero, d["K_iz"][T .< 0.1, 1])
    @test all(>(1.0e-15), d["K_iz"][:, findfirst(≥(4.0e6), u)])       # ½mₑu² = 46 eV
    # A beam's friction has every particle at v∥ = u_d, where the weight is one
    @test d["K_mom"][1, 50] ≈ d["K_mom_unweighted"][1, 50] rtol = 1.0e-3
    # At no drift and some tens of eV the weight favours fast electrons, whose cross section is smaller
    i = findfirst(≥(20.0), T)
    @test 0.75 < d["K_mom"][i, 1] / d["K_mom_unweighted"][i, 1] < 0.82
end

@testitem "Electron tables: the first of the run's closures decides which are loaded" setup = [MaxwellianClosureFixtures] begin
    kinetic = load_electron_RRCs()
    @test kinetic.closure === KineticClosure()
    @test all(getfield(kinetic, s) isa RRC_EoverP_Erg for s in IMPACT_SURFACES)

    closures = (MaxwellianClosure(), KineticClosure())
    maxwellian = load_electron_RRCs(closures)
    @test maxwellian.closure === MaxwellianClosure()
    @test all(getfield(maxwellian, s) isa RRC_T_ud for s in IMPACT_SURFACES)
    @test load_electron_RRCs(reverse(closures)).closure === KineticClosure()

    # what is read off the (T, u_d) file whatever the closure is the same
    @test maxwellian.Halpha.raw_data == kinetic.Halpha.raw_data

    # the type parameters are those of 0.2.0: the surfaces' types, not the closure
    @test kinetic isa Electron_RRCs{Float64, <:RRC_EoverP_Erg, <:RRC_T_ud}
    @test maxwellian isa Electron_RRCs{Float64, <:RRC_T_ud, <:RRC_T_ud}
    @test load_electron_RRCs((MaxwellianClosure(drift_weighted_momentum = false),)).closure ===
        MaxwellianClosure(drift_weighted_momentum = false)

    struct OtherClosure <: RAPID2D.RateClosure end
    @test_throws "electron–H₂" load_electron_RRCs((OtherClosure(),))

    # the run passes its own, at construction and when it initializes its tables again
    @test closure_RAPID().eRRCs.closure === KineticClosure()
    @test closure_RAPID(closures).eRRCs.closure === MaxwellianClosure()
end

@testitem "MaxwellianClosure: drift_weighted_momentum chooses the momentum coefficient alone" setup = [MaxwellianClosureFixtures] begin
    using RAPID2D.HDF5

    @test MaxwellianClosure() === MaxwellianClosure(drift_weighted_momentum = true)
    weighted = load_electron_RRCs((MaxwellianClosure(),))
    unweighted = load_electron_RRCs((MaxwellianClosure(drift_weighted_momentum = false),))
    h5open(joinpath(pkgdir(RAPID2D), "RRC_data", "eRRCs_T_ud.h5")) do f
        for s in MOMENTUM_SURFACES
            @test getfield(weighted, s).raw_data == read(f, string(s))
            @test getfield(unweighted, s).raw_data == read(f, replace(string(s), "K_mom" => "K_mom_unweighted"))
        end
    end
    for s in setdiff(IMPACT_SURFACES, MOMENTUM_SURFACES)
        @test getfield(weighted, s).raw_data == getfield(unweighted, s).raw_data
    end
end

@testitem "Maxwellian closure: a run's collision frequencies are the table's at (Tₑ, |u∥|)" setup = [MaxwellianClosureFixtures] begin
    RP = closure_RAPID((MaxwellianClosure(),))
    pla = RP.plasma
    update_RRCs!(RP)
    inside = RP.G.nodes.in_wall_nids
    @test !isempty(inside)
    at_state(s) = getfield(RP.eRRCs, s).itp((pla.Te_eV, abs.(pla.ue_para)))
    for (ν, s) in (
            (:ν_en_iz, :K_iz), (:ν_en_diss_iz, :K_diss_iz), (:ν_en_mom_tot, :K_mom),
            (:P_en_ela, :Kerg_ela), (:P_en_exc, :Kerg_exc), (:P_en_diss_exc, :Kerg_diss_exc),
        )
        @test getfield(pla, ν)[inside] == (pla.n_H2_gas .* at_state(s))[inside]
        @test all(>(0), getfield(pla, ν)[inside])
    end

    # no field in it: the rates of a (T, u_d) table do not see E/p
    ν = copy(pla.ν_en_iz)
    RP.fields.E_para_tot .+= 100.0
    update_RRCs!(RP)
    @test pla.ν_en_iz == ν
end

@testitem "Maxwellian closure: the rate Jacobian is the slope in Tₑ at fixed drift" setup = [MaxwellianClosureFixtures] begin
    RP = closure_RAPID((MaxwellianClosure(),))
    pla = RP.plasma
    k = first(RP.G.nodes.in_wall_nids)
    out = similar(pla.Te_eV)
    for s in (:K_iz, :K_mom, :Kerg_ela, :Kerg_exc, :Kerg_diss_exc)
        update_rate_jacobian!(RP, s, out)
        # the table is linear inside a cell, so the central difference is exact there
        δ, Te = 1.0e-4, pla.Te_eV[k]
        pla.Te_eV .= Te + δ
        high = get_electron_RRC(RP, s)[k]
        pla.Te_eV .= Te - δ
        low = get_electron_RRC(RP, s)[k]
        pla.Te_eV .= Te
        @test out[k] ≈ pla.n_H2_gas[k] * (high - low) / 2δ rtol = 1.0e-6
        @test !iszero(out[k])
    end

    # off the table the coefficient is frozen and has no slope
    for Te in (1.0e-5, 1.0e4)
        pla.Te_eV .= Te
        @test all(iszero, update_rate_jacobian!(RP, :Kerg_ela, out))
    end
end

@testitem "Maxwellian closure: the lowest mean energy is that of the coldest tabulated electrons" setup = [MaxwellianClosureFixtures] begin
    using RAPID2D: mean_energy_floor

    RP = closure_RAPID((MaxwellianClosure(),))
    floor_of(rp) = mean_energy_floor(rp)
    @test @inferred(floor_of(RP)) isa Float64
    @test floor_of(RP) == 1.5 * first(RP.eRRCs.Kerg_ela.T_eV)
end

@testitem "Maxwellian closure: the species report names its table, and refuses the other closure's" setup = [MaxwellianClosureFixtures] begin
    using RAPID2D: assemble_species_system, load_H2_Ion_RRCs, PlasmaConstants, species_report
    using RAPID2D.Particles: H, H2

    closures = (MaxwellianClosure(),)
    assemble(eRRCs) = assemble_species_system(
        (H2[0], H[0], H2[1], H[1]), Protium(), PlasmaConstants{Float64}(), eRRCs, load_H2_Ion_RRCs(); closures,
    )
    sys = assemble(load_electron_RRCs(closures))
    for label in (:iz, :diz, :dex)
        entry = only(filter(a -> a.reaction.label === label, sys.reactions))
        @test entry.closure === MaxwellianClosure()
    end
    @test occursin("Maxwellian, eRRCs_T_ud.h5 K_iz", species_report(sys))
    @test_throws "KineticClosure" assemble(load_electron_RRCs())
end

@testitem "Maxwellian closure: a driven uniform plasma settles, slower with the unweighted momentum coefficient" setup = [MaxwellianClosureFixtures] begin
    # Collisions and the field alone. The unweighted coefficient is the larger one in this range, so
    # the drift it settles at is the smaller.
    function saturated_drift(closure)
        RP = closure_RAPID((closure,); dt = 1.0e-7, t_end_s = 2.0e-4)
        for f in (
                :diffu, :convec, :Coulomb_Collision, :E_para_cancellation, :E_para_induction, :Ampere, :mean_ExB,
                :turb_ExB_mixing, :charge_sheet_field, :Ti_evolve, :Gas_evolve, :Include_ud_convec_term,
                :Include_ud_diffu_term, :Include_ud_pressure_term, :Include_Te_convec_term, :Include_Te_diffu_term,
            )
            setproperty!(RP.flags, f, false)
        end
        RP.flags.ud_evolve = RP.flags.Te_evolve = true
        run_simulation!(RP)
        k = first(RP.G.nodes.in_wall_nids)
        return abs(RP.plasma.ue_para[k]), RP.plasma.Te_eV[k]
    end
    u_weighted, T_weighted = saturated_drift(MaxwellianClosure())
    u_unweighted, T_unweighted = saturated_drift(MaxwellianClosure(drift_weighted_momentum = false))
    @test 2.0e6 < u_weighted < 2.4e6
    @test 1.7e6 < u_unweighted < 2.1e6
    @test 25 < T_unweighted < T_weighted < 33
end

@testitem "The old option name `closures` still works, with a deprecation warning" begin
    using RAPID2D
    config = SimulationConfig{Float64}(; NR = 8, NZ = 8, closures = (MaxwellianClosure(),))
    RP = @test_logs (:warn, r"reaction_rate_closures") match_mode = :any RAPID{Float64}(config)
    @test RP.config.reaction_rate_closures === (MaxwellianClosure(),)
    @test RP.eRRCs.closure === MaxwellianClosure()
end
