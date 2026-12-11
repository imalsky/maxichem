# Using it in a GCM

- Call it once per GCM step, after transport. Inputs (float64 CUDA tensors, one row per cell):
  - `x` [cells, species]: mole fractions in the order of `net.species`;
  - `T` [cells] in K; `P` [cells] in dyn cm^-2 (1 bar = 1e6); `dt` [cells] in s;
  - `h` [cells]: the step size the cell's last call returned (any positive value at the first call, for example 1e-10).
    It is only a first guess: the call clips it to [1e-12 s, dt], and a non-finite h acts as dt and is counted;
  - `J` [cells, branches]: photolysis rates in s^-1, one column per branch in the order of `net.photo` (each entry
    names its absorber and branch index as in the network file). Required with `photo=True`; use zeros at night.
- Outputs: the new `x`, the step size to keep, a per-cell `done` flag (the call finished and its result passed the
  guard) and the number of accepted steps, as a named tuple (`CallResult`: `x`, `h`, `done`, `steps`), which
  unpacks as before.
- Tolerances are arguments of every call, in Python keyword only (`rtol=1e-3, atol=1e-25`; also `max_steps=` and
  `J=`) and in the C++ caller (`rtol`, `atol`; a negative `atol` takes the export's default). Interface change: a
  Python call that passes `rtol`, `atol`, `max_steps` or `J` by position now raises TypeError; name them, as also the
  constructors' `drift`, `photo` and `cap`. The default atol, `kincuda.ATOL` = 1e-25 in mole fraction, follows
  trace species down to that level. A smaller atol (for example 1e-30) follows seeds of trace species further, at the
  cost of more steps: in one cool, thin, lit sulfur box (386 K, 9e-5 bar) S2 is off by 0.15 dex at 1e-25 and by 0.002
  dex at 1e-30 against a tight Radau reference. A GCM coupling should pass atol through as a setting.
- T, P and J stay fixed within a call. Cells never couple. The results do not depend on the batch size or the order of
  the cells, so domain decomposition does not change them.
- GCMs advect mass mixing ratios. Convert to mole fractions before the call and back after it. The chemistry conserves
  elements and mass: a call that passes the guard puts every element's share back to its input value (except shares
  near atol, and elements tied together), so rounding does not build up over a long run. Keep `h` per cell between
  calls and in restart files.
- The call refuses a cell below 300 K or above 3000 K (the NASA-9 fits reach 6000 K, but accuracy against VULCAN is
  checked only up to 3000 K), or with a non-finite x, T, P or dt, a negative mole fraction (clamp at 0 before
  the call), mole fractions that do not sum to 1 within `kincuda.X_SUM_TOL` = 1e-10 (normalize in float64 before the
  call), no mole fraction above 0, P <= 0 or so large that P / (k_B T) overflows, dt < 0, or a negative or non-finite J: the kernels do not step it, and the
  whole call raises ValueError (C++: `std::invalid_argument`) when any cell is refused, naming the count and the first
  cell of each kind. The sum is judged once, in the order the call kernel adds it. Reading the counts back for this is
  the call's one host sync. Inputs of the wrong shape, dtype or device raise before any launch.
- Optional, Python only: `reuse=solver.reuse_buffer(cells)` keeps each cell's first-try factors between calls
  ([method.md](method.md#reuse-across-calls)). Keep the buffer with the cells, each in the same row at every call
  (and in restart files, or start from a new zeroed one). It costs `solver.reuse_doubles` doubles per cell, 16 KB
  (NCHO_photo) or 23 KB (2025 sulfur): 22 GB and 32 GB at 1,382,400 cells. The measured gain in coupled runs is
  in notes.md (2026-12-10).
- Not done here: radiation, transport, condensation.
- From C++ (no Python in the time loop): `solver.export(folder)` writes the kernels (source and cubin for this GPU),
  their tables and the launch sizes; `cpp/maxichem.hpp` (`maxichem::Solver`, libtorch and the CUDA driver API) loads
  the export and launches the same kernels with the same arguments, so a call gives the same bits as in Python.
  Export on the machine that runs it (a cubin is for one GPU architecture). Build: `cmake -S cpp -B cpp/build
  -DPython3_EXECUTABLE=<python with torch> -DCUDAToolkit_ROOT=<CUDA toolkit>`. Check: `tests/test_export_cpp.py` writes
  an export and one call, and compares the C++ call with it bit for bit. Interface change: the C++ solver's sizes,
  names and counts are read-only accessors now (`chem.ns()`, `chem.nj()`, `chem.species()`, `chem.count()`, ...; the
  tensors come back as copies), and an export without photolysis takes no J or an empty [B, 0] one. The C++ call
  returns a `maxichem::CallResult`: structured bindings work as before, indexing does not (`r[i]` becomes `r.x`, `r.h`,
  `r.done`, `r.steps`). In Python, `ADSolver.vjp`'s cotangents are a `Cotangents` named tuple, not a dict
  (`cotangents["x"]` becomes `cotangents.x`).

## Tested environment

- Linux with an NVIDIA GPU. The kernels run in double precision, so their speed follows the GPU's fp64 throughput.
  Only the RTX 6000 Ada (sm_89) has been tested.
- No CUDA toolkit. The kernels are compiled at run time with NVRTC from the `nvidia-cuda-nvrtc-cu12` wheel.
- Python 3.11 or newer, NumPy and PyTorch with CUDA. Tested with Python 3.11, torch 2.10.0+cu128 and NumPy 2.4.6 (the
  environment of the snapy GCM), and with Python 3.12, torch 2.8.0+cu126 and NumPy 2.5.3.
- The network and NASA-9 files of VULCAN-JAX (its `src/vulcan3/thermo` folder). They are not bundled.
