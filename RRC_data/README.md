# Reaction-rate coefficients

HDF5 tables of the rate coefficients used by RAPID2D, which loads them when a run is initialized.

| file | contents | function of | grid |
|---|---|---|---|
| `eRRCs_EoverP_Erg.h5` | electron–H₂ collisions, averaged over non-Maxwellian electron distributions | reduced field `EoverP` [V/(m·Pa)], mean electron energy `Erg_eV` [eV] | 201 × 300 |
| `eRRCs_T_ud.h5` | electron–H₂ collisions and Hα emission, averaged over a shifted Maxwellian | temperature `T_eV` [eV], drift velocity `ud_para` [m/s] | 200 × 200 |
| `iRRCs_T_ud.h5` | H₂⁺–H₂ elastic and charge-exchange collisions, averaged over a shifted Maxwellian | temperature `T_eV` [eV], drift velocity `ud_para` [m/s] | 100 × 100 |

## Electron–H₂ collisions

`eRRCs_EoverP_Erg.h5` is the table introduced in the
[Nuclear Fusion paper](https://doi.org/10.1088/1741-4326/aec894). Its coefficients are averaged over
the non-Maxwellian electron distributions of BREAK kinetic simulations, and are functions of the
reduced field $E/p$ and the mean electron energy $\bar{\varepsilon}_\mathrm{e}$. They give the
reaction frequency, the momentum-transfer frequency and the power loss of an electron:

$$
\nu_\alpha = n_\mathrm{gas} K_\alpha, \qquad
\nu_\mathrm{mom} = n_\mathrm{gas} K_\mathrm{mom}, \qquad
P_\alpha = n_\mathrm{gas} K_\alpha^{(\varepsilon)}
$$

Here $\alpha$ is one of five reaction groups (Table 1 of the paper):

| group | representative reaction | threshold [eV] |
|---|---|---|
| Elastic scattering | e + H₂ → e + H₂ | none |
| Excitation | e + H₂ → e + H₂* | 0.0441 (rotational), 0.516 (vibrational), 11.2–14.9 (singlets) |
| Dissociative excitation | e + H₂ → e + 2H | 8.9–11.8 (triplets) |
| Ionization | e + H₂ → 2e + H₂⁺ | 15.426 |
| Dissociative ionization | e + H₂ → 2e + H⁺ + H | 35 |

`eRRCs_T_ud.h5` holds the same coefficients averaged over a shifted Maxwellian, with the same
cross sections and dataset names.

The unit and meaning of each dataset are stored in the files as HDF5 attributes.

## Choosing the closure

A run uses the kinetic closure, `eRRCs_EoverP_Erg.h5`, unless its configuration says otherwise:

```julia
config = SimulationConfig{Float64}(reaction_rate_closures = (MaxwellianClosure(),))   # shifted Maxwellian
```

The momentum-transfer coefficient $K_\mathrm{mom}$ is weighted by the parallel velocity,
$\langle\sigma v v_\parallel\rangle/u_\parallel$, in both tables. The conventional average
$\langle\sigma v\rangle$ is available for the shifted Maxwellian:

```julia
reaction_rate_closures = (MaxwellianClosure(drift_weighted_momentum = false),)
```
