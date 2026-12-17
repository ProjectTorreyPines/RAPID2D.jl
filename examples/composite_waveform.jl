# Response of electrons in H₂ to a prescribed electric field that rises and falls in steps and ramps:
# the RAPID2D result of Fig. 7 in Yoo, Nucl. Fusion 67, 036013 (2026), doi:10.1088/1741-4326/aec894.
#
# A uniform plasma at a fixed gas pressure of 2 mPa, with electron–H₂ collisions only: no transport,
# no Coulomb collisions and no gas depletion. The field is stepped up to E/p = 66.7, 133 and
# 200 V/(m·Pa), ramped to a flat top at 300, and brought down in the reverse order. It is a plain
# function of time, given to the run by `callback_before_step`.
#
#   julia --project=examples examples/composite_waveform.jl

include("common.jl")

const GAS_PRESSURE = 2.0e-3   # Pa

"The reduced field E/p [V/(m·Pa)] at time `t` [s]: five stages of 1 ms, symmetric about 2.5 ms."
function reduced_field(t)
    t_ms = min(t, 5.0e-3 - t) * 1.0e3
    t_ms < 1 && return 200 / 3 * clamp(floor(3 * t_ms) + 1, 1, 3)   # three steps of 1/3 ms
    t_ms < 2 && return 200 + 100 * (t_ms - 1)                       # ramp
    return 300.0                                                    # flat top
end
electric_field(t) = reduced_field(t) * GAS_PRESSURE   # V/m

name = "composite_waveform"
config = SimulationConfig{Float64}(
    manual = ManualSetup{Float64}(R = (0.99, 1.01), Z = (-0.01, 0.01), BR = 0.0, BZ = 0.0, Eϕ = electric_field(0.0)),
    NR = 10, NZ = 10, R0B0 = 1.0, prefilled_gas_pressure = GAS_PRESSURE,
    dt = 1.0e-6, t_end_s = 5.0e-3, snap0D_Δt_s = 10.0e-6, snap2D_Δt_s = 1.0e-3,
    Output_path = output_dir(name),
)
RP = setup(
    config;
    src = true, Atomic_Collision = true, ud_evolve = true, Te_evolve = true,
    diffu = false, convec = false, Coulomb_Collision = false, Spitzer_Resistivity = false,
    mean_ExB = false, turb_ExB_mixing = false, charge_sheet_field = false,
    E_para_cancellation = false, E_para_induction = false, Ampere = false,
    Ti_evolve = false, Gas_evolve = false, update_ni_independently = false,
    secondary_electron = false, negative_n_correction = false,
    Include_ud_convec_term = false, Include_ud_diffu_term = false, Include_ud_pressure_term = false,
    Include_Te_convec_term = false, Include_Te_diffu_term = false,
    limit_acceleration = (state = false, factor = 0.5),
)

# The waveform, written to the prescribed toroidal field before each step.
function apply_waveform(RP)
    fill!(RP.fields.Eϕ_presc, electric_field(RP.time_s))
    return nothing
end

@time run_simulation!(RP; callback_before_step = apply_waveform)

s = RP.diagnostics.snaps0D
k = argmin(abs.(s.time_s .- 3.0e-3))
@printf(
    "end of the E/p = 300 flat top: growth rate %.2f ms⁻¹ | |u∥| %.2f × 10⁶ m/s | Tₑ %.1f eV\n",
    s.eGrowth_rate[k] * 1.0e-3, abs(s.ue_para[k]) * 1.0e-6, s.Te_eV[k],
)

t = s.time_s .* 1.0e3
t_fine = range(0, 5, length = 5001)
panel(x, y, title, ylabel; kw...) = plot(
    x, y; title, ylabel, lw = 2, c = "#E69F00", xlims = (0, 5), titlefontsize = 10, titlelocation = :left, legend = false, kw...
)
pa = panel(
    t_fine, electric_field.(t_fine .* 1.0e-3), "(a) applied electric field", "E (V/m)";
    c = :gray30, fillrange = 0, fillalpha = 0.15, ylims = (0, 0.7),
)
pb = panel(t, s.eGrowth_rate .* 1.0e-3, "(b) growth rate", "γ (ms⁻¹)")
pc = panel(t, abs.(s.ue_para) .* 1.0e-6, "(c) drift velocity", "|u∥| (10⁶ m/s)")
pd = panel(t, s.Te_eV, "(d) electron temperature", "Tₑ (eV)"; xlabel = "time (ms)")
fig = plot(pa, pb, pc, pd; layout = (4, 1), size = (750, 1000), left_margin = 8Plots.mm)

out = config.Output_path
savefig(fig, joinpath(out, "composite_waveform.png"))
println("outputs in ", out)
