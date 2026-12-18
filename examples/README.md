# Examples

Scripts for the start-up physics in RAPID2D, from single mechanisms to the whole start-up sequence.
Each script sets a configuration and flags, runs, and writes plots and animations.

## Running

```
julia --project=examples -e 'using Pkg; Pkg.instantiate()'   # once
julia --project=examples examples/townsend_avalanche.jl
```

The examples environment uses the RAPID2D of the parent directory and needs Julia 1.11 or later.
Outputs go to `examples/output/<name>/`. A script that compares its result with a prediction writes
the outcome, PASS or FAIL, into the name of its figure.

`plot_run.jl` draws the figures of a finished run again from its output folder alone:

```
julia --project=examples examples/plot_run.jl examples/output/full_startup
```

With `--profiles` it draws only the flux-surface-averaged profiles, with `--halpha` only the Hα
emission, and with `--presentation` only the movie for slides.

## Scripts

### Start-up scenarios

| script | physics | field and geometry | simulated time |
|---|---|---|---|
| `townsend_avalanche.jl` | electron avalanche with atomic reactions and transport | single-quadrupole null, box wall | 0.8 ms |
| `selfE_avalanche.jl` | the same avalanche with self-generated electric fields and turbulent E×B mixing | single-quadrupole null, box wall | 4 ms |
| `full_startup.jl` | from the avalanche to the plasma current and closed flux surfaces | single-quadrupole null, box wall | 10 ms |
| `kstar_reference.jl` | the same sequence in a KSTAR discharge scenario | KSTAR, time-varying external field | 59 ms |

### Single mechanisms

| script | physics |
|---|---|
| `composite_waveform.jl` | electron growth rate, drift and temperature under a prescribed E(t), from electron–H₂ collisions alone, with the kinetic and the Maxwellian closures: the RAPID2D results of Fig. 7 in the [Nuclear Fusion paper](https://doi.org/10.1088/1741-4326/aec894) |
| `current_diffusion.jl` | inductive current rise in a current filament, compared with an L/R circuit |
| `ohmic_heating.jl` | Ohmic heating with Coulomb collisions, compared with 0D theory |
| `closed_surface_current.jl` | current on closed flux surfaces whose conductivity varies along each surface |
| `xpoint_mixing.jl` | mixing of parallel flow and electron temperature along field lines, near an X-point |

### Field geometry

| script | content |
|---|---|
| `field_line_tracing.jl` | field-line following on the (R, Z) grid |
| `flux_surface_average.jl` | flux-surface averages and the safety factor |
| `connection_length.jl` | connection lengths of start-up fields with a null |

### Coupled momentum, field and circuit equations

The scripts in `coupled_step/` are small problems in which the electron parallel momentum, Ampère's
law and the circuits of coils and conducting structures advance together. Most compare the
simulation with a circuit model or with flux conservation:

| script | setup |
|---|---|
| `two_coils.jl` | two coupled loops without plasma |
| `coil_driven_column.jl` | a plasma column driven by a coil |
| `density_doubling.jl`, `density_growth_dt.jl` | a driven column whose density rises, next to a superconducting loop |
| `column_pushed_toward_loop.jl`, `column_shifted_in_shell.jl` | a column moving toward a superconducting loop, or inside a conducting shell |

The `picard_*.jl` scripts and `gate_crossing_dense_column.jl` check the coupled solver itself.

## Input data

- `data/SingleQuad_LV=+5.dat`: a single-quadrupole null with a 5 V loop voltage. The file holds B_R,
  B_Z, ψ and the loop voltage on a 141 × 121 (R, Z) grid over 0.8–2.2 m × −1.2–1.2 m. One file is a
  static field. A directory of such files, one per time slice, is interpolated in time.
- `data/box_wall.dat`: a rectangular wall, 1–2 m × −1–1 m.

Both are passed through `SimulationConfig(inputs = InputPaths(field = …, wall = …))`.

`kstar_reference.jl` and `connection_length.jl` need device inputs that are not in the repository.
Set `RAPID_INPUT_PATH` to the directory that holds them.

## Step callbacks

`run_simulation!` calls `callback_before_step(RP)` once the inputs of the step are set, before it
solves, and `callback_after_step(RP)` at the end of the step. Anything callable with `RP` works, and
it can capture any other state it needs:

```julia
ne_before = similar(RP.plasma.ne)
dne = Float64[]
run_simulation!(RP;
    callback_before_step = rp -> copyto!(ne_before, rp.plasma.ne),
    callback_after_step = rp -> push!(dne, maximum(abs, rp.plasma.ne .- ne_before)),
)
```

A callback that changes the plasma state (densities, temperatures, velocities) must call
`RAPID2D.update_transport_quantities!(RP)` afterwards, so that the next step uses the rates and
transport coefficients of the new state.

`townsend_avalanche.jl` uses plain functions as callbacks. `composite_waveform.jl` prescribes the
electric field from one, by writing `RP.fields.Eϕ_presc` before each step.

## Shared functions

`common.jl` holds what the scripts share: `setup` (configuration, flags and initialization), `run!`,
the plots and animations, and `recorder`, a per-step record for `callback_after_step`.
