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


def tpr_ppv(vrais, estimes):
    """vrais, estimes : xarray (nb événements, nb canaux).
    Renvoie : tpr, ppv, nb de doublons, nb de fantômes."""
    idx_test, idx_true, classif = classification_true(vrais, estimes, return_classif=True)
    nb_trouves = len(idx_test)
    fantomes = int(np.sum(classif == 0))              # plus proches de l'événement nul
    doublons = len(estimes) - nb_trouves - fantomes   # le reste
    tpr = nb_trouves / len(vrais)
    ppv = nb_trouves / len(estimes) if len(estimes) > 0 else float("nan")
    return tpr, ppv, doublons, fantomes


if __name__ == "__main__":
    vrais = [[3, 1, -2, 0, 4, -3, 2, -1, 0, 1],
             ...]
    estimes = [[3, 1, -2, 0, 4, -3, 2, -1, 0, 1],
               ...]
    vrais = xr.DataArray(np.array(vrais, float), dims=("event", "channel"))
    estimes = xr.DataArray(np.array(estimes, float), dims=("event", "channel"))
    print(tpr_ppv(vrais, estimes))