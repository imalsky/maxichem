"""Reuse of a cell's first-try factors across calls (CudaSolver.reuse_buffer; docs/method.md)."""

import pytest
import torch

from maxichem import kincuda

pytestmark = pytest.mark.gpu
DT = 70.0  # s: a GCM chemistry step, at which settled cells take one try per call
SETTLE = 1e4  # s: the call that settles the recorded starts
T_CHANGE = 1e-3  # relative: the change of T between calls, the size of a GCM step's (docs/gcm.md)
# dex, on the scored gases: a reused try is a step of the same method with an older Jacobian, accepted by the same
# error control at rtol 1e-3, so the two calls differ within that error; the bar is the project's bound for a cheaper
# scheme (CLAUDE.md, GCM-side work). Measured 1.1e-3 (NCHO_photo) and 1.3e-3 (sulfur)
REUSE_TOLERANCE = 0.01


def test_reuse_repeats_a_fresh_call_and_stays_close_after_a_change(parity, verdict):
    cells = 256
    solver, network = parity.solver, parity.network
    x0, T, P = parity.starts(cells, 11, 0.0)
    xs, _, _, _ = solver(x0, T, P, parity.full(cells, SETTLE), parity.full(cells, 1e-6))
    dt, h = parity.full(cells, DT), parity.full(cells, DT)
    plain = solver(xs, T, P, dt, h)
    buffer = solver.reuse_buffer(cells)
    first = solver(xs, T, P, dt, h, reuse=buffer)
    stored = int((buffer[:, 0] == 1.0).sum())
    # the same state: a reused try takes the bits a fresh one would
    again = solver(xs, T, P, dt, h, reuse=buffer)
    same = all(torch.equal(a, b) for r in (first, again) for a, b in zip(r, plain, strict=True))
    verdict(
        "reuse, same state",
        same and stored > cells // 2,
        f"{stored} of {cells} cells stored factors; both calls bitwise the call without a buffer: {same}",
    )
    # another state: reused factors give other bits, within the method's error
    warmer = (T * (1.0 + T_CHANGE)).clamp(max=kincuda.T_MAX)  # the call refuses T above T_MAX
    fresh = solver(plain.x, warmer, P, dt, plain.h)
    reused = solver(plain.x, warmer, P, dt, plain.h, reuse=buffer)
    differs = int((reused.x != fresh.x).any(1).sum())
    gases = network.gas_index
    worst = float(network.floored(reused.x[:, gases], fresh.x[:, gases]).max())
    done = bool(reused.done.all())
    ok = done and differs > 0 and worst <= REUSE_TOLERANCE
    verdict(
        "reuse, T changed by 1e-3",
        ok,
        f"{differs} of {cells} cells differ from fresh; worst {worst:.2e} dex; done {done}",
    )


def test_a_wrong_buffer_is_refused(parity):
    cells = 8
    x0, T, P = parity.starts(cells, 12, 0.0)
    good = parity.solver.reuse_buffer(cells)
    for bad in (good[:-1], good.float(), good[:, :-1], good.t().contiguous().t()):
        with pytest.raises(ValueError, match="reuse: this solver's reuse_buffer"):
            parity.solver(x0, T, P, parity.full(cells, DT), parity.full(cells, DT), reuse=bad)
