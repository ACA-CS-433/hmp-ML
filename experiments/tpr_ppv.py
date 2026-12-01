# Adapted from hmp.simulations.classification_true (G. Weindel):
# same logic, plus an optional `return_classif` argument that also returns,
# for each estimated event, its closest candidate (0 = null event).

import numpy as np
import xarray as xr

def classification_true(
    true_topo: xr.DataArray, 
    test_topo: xr.DataArray,     
    return_classif: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Classifies events as belonging to one of the true events.

    Parameters
    ----------
    true_topo : xarray.DataArray
        Topographies for the true events simulated, obtained from
        `utils.event_channels(epoch_data, test_estimates, mean=True)`.
    test_topo : xarray.DataArray
        Topographies for the events found in the estimation procedure, obtained from
        `utils.event_channels(epoch_data, true_estimates, true_init, mean=True)`.

    Returns
    -------
    idx_true_positive : np.ndarray
        Indices of the true events found in the test estimation.
    corresp_true_idx : np.ndarray
        Indices in the test estimate that correspond to the true events.
    """
    test_topo = (test_topo.copy() - test_topo.mean(axis=1)) / test_topo.std(
        axis=1
    )
    true_topo = (true_topo.copy() - true_topo.mean(axis=1)) / true_topo.std(
        axis=1
    )
    true0 = np.vstack(
        (np.zeros(true_topo.shape[1]), true_topo)
    )  # add a zero electrode event
    classif = np.zeros(
        test_topo.shape[0], dtype=int
    )  # array of categorization in true events
    classif_vals = np.zeros(test_topo.shape[0])  # values of the squared diff
    for i, test_ev in enumerate(test_topo):
        all_distances = np.zeros(len(true0))
        for j, true_ev in enumerate(true0):
            all_distances[j] = np.median(np.abs(true_ev - test_ev))
        classif[i] = np.argmin(all_distances)
        classif_vals[i] = all_distances[classif[i]]

    mapping_true = {}
    for test_idx, (idx, val) in enumerate(zip(classif, classif_vals)):
        if idx > 0 and (idx not in mapping_true or val < mapping_true[idx][0]):
            mapping_true[idx] = (val, test_idx)

    corresp_true_idx = np.array(list(mapping_true.keys())) - 1
    idx_true_positive = np.array([test_idx for _, test_idx in mapping_true.values()])
    if return_classif:
        return idx_true_positive, corresp_true_idx, classif
    return idx_true_positive, corresp_true_idx


def tpr_ppv(true_topo, test_topo, ghosts=None):
    """Compute the TPR and PPV, and count duplicates and ghosts among the estimated events.

    Parameters
    ----------
    true_topo : xarray.DataArray
        Topographies of the true events, shape (n_events, n_channels).
    test_topo : xarray.DataArray
        Topographies of the estimated events, shape (n_events, n_channels).
    ghosts : array-like of bool, optional
        One boolean per estimated event, True if the event is a ghost according to an
        external criterion (e.g. the hallucination metric). Events flagged as ghosts are
        excluded from the matching with the true events.
        If None (default), ghosts are the estimated events closest to the null event,
        which only makes sense on Gaussian simulations.

    Returns
    -------
    tpr : float
        Share of the true events that were found.
    ppv : float
        Share of the estimated events that are true events (nan if there are none).
    n_duplicates : int
        Estimated events that are neither found nor ghosts.
    n_ghosts : int
        Estimated events flagged as ghosts.
    """
    n_test = len(test_topo)
    if ghosts is None:
        idx_test, _, classif = classification_true(true_topo, test_topo, return_classif=True)
        n_found = len(idx_test)
        n_ghosts = int(np.sum(classif == 0))  # closest to the null event
    else:
        ghosts = np.asarray(ghosts, dtype=bool)
        if ghosts.shape != (n_test,):
            raise ValueError(f"ghosts must have one value per estimated event ({n_test}), got shape {ghosts.shape}")
        n_ghosts = int(ghosts.sum())
        kept = test_topo[np.flatnonzero(~ghosts)]  # events that are not ghosts
        idx_test, _ = classification_true(true_topo, kept)
        n_found = len(idx_test)
    n_duplicates = n_test - n_found - n_ghosts  # remaining unmatched events
    tpr = n_found / len(true_topo)
    ppv = n_found / n_test if n_test > 0 else float("nan")
    return tpr, ppv, n_duplicates, n_ghosts