# RAPID2D.jl

[![CI](https://github.com/ProjectTorreyPines/RAPID2D.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ProjectTorreyPines/RAPID2D.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/github/ProjectTorreyPines/RAPID2D.jl/graph/badge.svg?token=BHeyEDF71T)](https://codecov.io/github/ProjectTorreyPines/RAPID2D.jl)
[![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)

RAPID2D (Rapid Analysis of Plasma Initiation and Dynamics in Two Dimensions) is a 2D fluid code for tokamak plasma start-up. It advances the plasma density, parallel flow and temperature together with the electromagnetic fields on the (R, Z) plane of a realistic device geometry.

Its electron–neutral collision model uses reaction rates tabulated from kinetic simulations, so that non-Maxwellian electron kinetics are retained at the cost of a fluid calculation. This model is described in [[1]](#references).

## Installation

RAPID2D is registered in the [FuseRegistry](https://github.com/ProjectTorreyPines/FuseRegistry.jl). Add the registry once, then install the package:

```julia
using Pkg
Pkg.Registry.add("General")
Pkg.Registry.add(url = "https://github.com/ProjectTorreyPines/FuseRegistry.jl.git")
Pkg.add("RAPID2D")
```

Precompiling RAPID2D includes a short run of the default simulation and takes about a minute, so that a first run starts in seconds rather than after a minute of compiling.

RAPID2D requires Julia 1.10 or later and runs on Linux and macOS. Windows is not supported, because the ADIOS2 library used for output has no Windows build.

Example scripts are in [`examples/`](examples/README.md).

## Status

Version 0.2.0 accompanies the publication of [[1]](#references). It contains the electron–H₂ collision model of that paper and the rate table the model uses ([`RRC_data/`](RRC_data/README.md)).

The other parts of the code, such as spatial transport, self-consistent fields and wall interactions, are under active development and will be described in separate publications. Their models and interfaces may change between versions.

## Citation

If you use RAPID2D in your work, please cite:

```bibtex
@article{yoo2026rapid2d,
  author  = {Yoo, Min-Gu},
  title   = {Fluid modeling of electron--neutral collisions with non-{Maxwellian} electron kinetics for tokamak plasma start-up},
  journal = {Nuclear Fusion},
  volume  = {67},
  number  = {3},
  pages   = {036013},
  year    = {2026},
  doi     = {10.1088/1741-4326/aec894}
}
```

## References

1. M.-G. Yoo, "Fluid modeling of electron–neutral collisions with non-Maxwellian electron kinetics for tokamak plasma start-up," *Nucl. Fusion* **67**, 036013 (2026). [doi:10.1088/1741-4326/aec894](https://doi.org/10.1088/1741-4326/aec894)

The kinetic code BREAK, from which the rate table is generated, and the start-up physics studied with it:

2. M.-G. Yoo *et al.*, "Development of 2D implicit particle simulation code for ohmic breakdown physics in a tokamak," *Comput. Phys. Commun.* **221**, 143–159 (2017). [doi:10.1016/j.cpc.2017.08.009](https://doi.org/10.1016/j.cpc.2017.08.009)
3. M.-G. Yoo *et al.*, "Evidence of a turbulent ExB mixing avalanche mechanism of gas breakdown in strongly magnetized systems," *Nat. Commun.* **9**, 3523 (2018). [doi:10.1038/s41467-018-05839-5](https://doi.org/10.1038/s41467-018-05839-5)
4. M.-G. Yoo and Y.-S. Na, "Understanding the electromagnetic topology during the ohmic breakdown in tokamaks considering self-generated electric fields," *Plasma Phys. Control. Fusion* **64**, 054008 (2022). [doi:10.1088/1361-6587/ac5bb6](https://doi.org/10.1088/1361-6587/ac5bb6)

## License

RAPID2D is released under the [Apache License 2.0](LICENSE).

## Contact

Min-Gu Yoo (General Atomics), yoom@fusion.gat.com · [LinkedIn](https://www.linkedin.com/in/min-gu-yoo-704773230)
