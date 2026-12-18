export RateClosure, KineticClosure, MaxwellianClosure

# How a reaction's rate is averaged over the distribution of the colliding particles: the choice
# `config.reaction_rate_closures` holds. Included before `types.jl`.

"""
    RateClosure

How a rate coefficient is averaged over the distribution of the colliding particles. A process
provides its rate in a closure by a method of `rate_data`; a run takes, for each process, the
first closure in `config.reaction_rate_closures` the process has data in.
"""
abstract type RateClosure end

"""
    KineticClosure()

Averaged over BREAK's kinetic, non-Maxwellian electron distribution and tabulated in (E/p, Ē):
electron impact on H₂ so far.
"""
struct KineticClosure <: RateClosure end

"""
    MaxwellianClosure(; drift_weighted_momentum = true)

The traditional closure: averaged over a Maxwellian, or a shifted Maxwellian, at the colliding
species' temperature (fits and (T, u_d) tables).

`drift_weighted_momentum` chooses the electron–H₂ momentum-transfer coefficient: weighted by the
parallel velocity, ⟨σ v v∥⟩/u∥, as in the kinetic-closure table (`true`), or the conventional average ⟨σ v⟩
(`false`).
"""
@kwdef struct MaxwellianClosure <: RateClosure
    drift_weighted_momentum::Bool = true
end

"""
    ElectronTableClosure

The closures the electron–H₂ tables exist in ([`Electron_RRCs`](@ref)).
"""
const ElectronTableClosure = Union{KineticClosure, MaxwellianClosure}
