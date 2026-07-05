from __future__ import annotations

import os

import swyft
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor

from dark_siren_sbi.config import RunConfig
from dark_siren_sbi.simulator import DarkSirenSimulator


def get_or_init_store(config: RunConfig, store_path, store_sync_path) -> swyft.ZarrStore:
    simulator = DarkSirenSimulator(config)
    needs_init = not os.path.exists(str(store_path))
    store = swyft.ZarrStore(str(store_path), sync_path=str(store_sync_path))
    if needs_init:
        shapes, dtypes = simulator.get_shapes_and_dtypes()
        store.init(config.simulation.n_samples, config.simulation.batch_size, shapes, dtypes)
    elif len(store) < config.simulation.n_samples:
        # Grow an already-filled store in place (e.g. bumping n_samples in the config to add
        # more sims later) rather than only ever supporting a fresh store from scratch. The new
        # slots start at sim_status == 0, so the fill loop below picks them up like any other
        # unfilled slot; the existing simulated entries are untouched.
        store.reset_length(config.simulation.n_samples)
    return store


def fill_store_parallel(config: RunConfig, store_path, store_sync_path) -> swyft.ZarrStore:
    """joblib-parallel store fill.

    Generalizes the notebook's existing
    `while store.sims_required > 0: Parallel(n_jobs=...)(delayed(...) for _ in range(n_jobs))`
    pattern (recon_darksirens_guillermo.ipynb, store-filling cell) into a
    config-driven, reusable function -- this is the same parallelism already
    used today, not new.
    """
    store = get_or_init_store(config, store_path, store_sync_path)

    def _simulate_chunk():
        # Each worker opens its own ZarrStore handle and builds its own
        # Simulator: DarkSirenSimulator caches self.dL/self.sigma_dL as
        # mutable instance state during sample(), so sharing one Python
        # object across process boundaries would race. Cross-process write
        # coordination is handled by zarr's own file locking via sync_path.
        worker_store = swyft.ZarrStore(str(store_path), sync_path=str(store_sync_path))
        worker_simulator = DarkSirenSimulator(config)
        worker_store.simulate(
            worker_simulator,
            max_sims=config.simulation.batch_size,
            batch_size=config.simulation.batch_size,
        )

    while store.sims_required > 0:
        Parallel(n_jobs=config.simulation.n_jobs)(
            delayed(_simulate_chunk)() for _ in range(config.simulation.n_jobs)
        )
        store = swyft.ZarrStore(str(store_path), sync_path=str(store_sync_path))
        # loky reuses the same worker processes across loop iterations by default; on long
        # runs (100k+ samples) per-call memory growth inside compute_GWmock's dependencies
        # (e.g. astropy/scipy caches) accumulates within those long-lived workers until the
        # job's memory budget is exceeded. Killing the pool here forces fresh workers next
        # iteration, bounding per-worker memory to one chunk's worth of calls.
        get_reusable_executor().shutdown(kill_workers=True)

    return store.get_sample_store()
