# maxichem

`maxichem` is a GPU chemistry solver for exoplanet atmospheres. It runs [VULCAN](https://github.com/exoclime/VULCAN)
chemical networks, with photolysis, for many independent cells at once. It is built to be the chemistry step of a
general circulation model (GCM).

- Method: [docs/method.md](docs/method.md)
- Using it in a GCM, from Python or C++: [docs/gcm.md](docs/gcm.md)
- API: [docs/api.md](docs/api.md)
- Networks: [docs/networks.md](docs/networks.md)
- Accuracy and speed: [docs/results.md](docs/results.md)
- Tests: [docs/testing.md](docs/testing.md)
- Contributing: [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md)
- Bug reports: https://github.com/imalsky/maxichem/issues

## Features

- Reads any VULCAN-format network up to 254 species. The defaults are the C-H-N-O network (69 species) and the sulfur
  network (91 species) of [VULCAN-JAX](https://github.com/imalsky/VULCAN3).
- Photolysis, with the rates given per cell by the caller.
- A stiff, adaptive integrator (Rodas3) that conserves elements. A cell that fails is flagged and counted.
- Tested against VULCAN from 300 to 3000 K and 1e-5 to 100 bar. The target is 0.1 dex on the main gases;
  [docs/results.md](docs/results.md) lists the results and the misses.
- About 0.4 microseconds per cell per call on one RTX 6000 Ada, for the C-H-N-O network on gas that changes little
  between calls.
- Derivatives of a call, as tangent and adjoint kernels.
- A C++ caller, so a GCM needs no Python in its time loop.

## Requirements

- Linux with an NVIDIA GPU. Only the RTX 6000 Ada has been tested.
- Python 3.11 or newer, with NumPy and PyTorch with CUDA. No CUDA toolkit is needed.
- The network and NASA-9 files of VULCAN-JAX (its `src/vulcan3/thermo` folder). They are not bundled. Set
  `VULCAN_THERMO` to that folder.

## Install

    git clone https://github.com/imalsky/maxichem.git
    cd maxichem
    pip install -e .

## Quick start

    VULCAN_THERMO=/path/to/VULCAN-JAX/src/vulcan3/thermo python examples/quickstart.py

The example relaxes 512 cells to equilibrium, then runs five GCM-like calls with photolysis. In short:

```python
import torch
from maxichem import CudaSolver, VulcanNetwork

th = "/path/to/VULCAN-JAX/src/vulcan3/thermo"
net = VulcanNetwork(f"{th}/NCHO_photo_network.txt", f"{th}/NASA9")
solver = CudaSolver(net, torch.device("cuda"), photo=True)

# float64 CUDA tensors, one row per cell: mole fractions x, T in K, P in dyn cm^-2, dt and h in s, J in s^-1
x, h, done, steps = solver(x, T, P, dt, h, J=J)
```

## Citation

maxichem has no paper yet; `CITATION.cff` describes the software. The networks are VULCAN's, so please also cite
VULCAN (see its repository for the papers).

An earlier neural-network emulator from this project is described in I. Malsky et al., "Accelerating Chemical Kinetics
for Exoplanet Atmospheres using Neural Networks", arXiv:2609.00428. Its code is at tag `paper-v1` of
[Autoregressive-Chemulator](https://github.com/imalsky/Autoregressive-Chemulator).

## License

MIT (`LICENSE`). VULCAN and VULCAN-JAX are separate projects under their own licenses. This repository only reads
their network and thermodynamic files.
