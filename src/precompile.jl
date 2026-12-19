# A short run of the default path, compiled into the package image when the package is
# precompiled, so that a first run of the defaults does not spend a minute compiling it. It adds
# about a minute to the precompilation. Code the run does not reach (a field file, Ampère, the
# coils, another float type) still compiles on first use; a field file or Ampère, which share most
# of the default path, take a few seconds. A development environment, which precompiles after every
# edit, can skip the run in its LocalPreferences.toml:
#
#     [RAPID2D]
#     precompile_workload = false

# COV_EXCL_START: this code runs only while the package precompiles, where coverage never sees it
using PrecompileTools: @compile_workload
using Logging: with_logger, NullLogger

# The default manual setup and the default flags on a 10x10 grid: construction, initialize!, and
# three steps through field-line following, the snapshots and their files. Nothing is printed, and
# nothing is kept.
@compile_workload begin
    mktempdir() do out
        with_logger(NullLogger()) do
            redirect_stdout(devnull) do
                config = SimulationConfig{Float64}(;
                    NR = 10, NZ = 10, R0B0 = 3.0, prefilled_gas_pressure = 2.0e-3,
                    dt = 1.0e-6, t_end_s = 3.0e-6, snap0D_Δt_s = 1.0e-6, snap2D_Δt_s = 2.0e-6,
                    Output_path = out,
                )
                RP = RAPID{Float64}(config)
                initialize!(RP)
                run_simulation!(RP)
            end
        end
    end
    reset_timer!(RAPID_TIMER)   # the run's timings would otherwise ship in the image
end
# COV_EXCL_STOP
