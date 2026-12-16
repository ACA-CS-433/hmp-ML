# from multiprocessing import Pool
## Importing the package
import hmp

## Imports and code specific to the simulation (see tutorial 3 and 4 for real data)
import os
import seaborn as sns
import xarray as xr
import numpy as np
import mne
from hmp import simulations
from scipy.stats import gamma
import matplotlib.pyplot as plt
import time
from itertools import combinations_with_replacement, permutations, product
from hmp.distributions import Gamma, Weibull, Wald

# Local files, to keep next to this script
from tpr_ppv import tpr_ppv, classification_true as classification_with_null
from hmp.evaluation.metrics import event_update, update_summary, flag_hallucinations

n_iterations = 250

source_index = [44, 42, 14, 17]
version = hmp.__version__
cpus = 15
path = os.path.join('simulated/')#Where simulated data will go, create that folder if you don't have it where you're executing the code

#Fixed simulation parameters
frequency = 10.
AMPLITUDES = [2e-8, 5e-8]  # source amplitude
EPOCH_TMAX = 5.  # s, longer than the default (2 s) so long trials are not lost

event_width = 50
n_events = 3
n_trials = 100#Number of trials to simulate
sfreq = 100
n_comp = 5
loc_ms = 50 # Location of the inner stages in ms
locations = np.array([0] + [loc_ms]*(n_events - 1) + [0])

#Variable simulation parameters
distributions = [['gamma',2],['gamma',3],['gamma',4],
             ['weibull',2],['weibull',3],['weibull',4],
             ['wald',.25],['wald',.5],['wald',1]]
all_combinations = list(product(distributions,distributions))
criteria = ['null_event', 'hallucination_metric'] #Definitions of a ghost event
MSTEPS = ['mean', 'closed_form', 'numerical'] 
scores = ['tpr', 'ppv', 'n_duplicates', 'n_ghosts'] #Same order as the output of tpr_ppv
# Per estimated event (in time order), to compare the two ghost criteria event by event
event_flags = ['ghost_null', 'ghost_metric', 'metric_diff_median', 'metric_diff_median_ref']
MAX_EST_EVENTS = 25  # size of the per-event arrays; unused slots stay NaN

def preprocessing_fn(data, montage, events, 
                   verbose, preprocessing_kwargs):
    return data, events

def simulate(sources, random_means_list, true_combination, iteration, amplitude):
    files = simulations.simulate(sources, n_trials, 1, '%s_%s_%s_%s_%s_%s'%(true_combination[0], true_combination[1],iteration, amplitude, n_trials, version), path=path, 
                    overwrite=False, sfreq=sfreq, seed=iteration)

    #Recover info from simulation
    events = np.load( files[0][1])
    resp_trigger = int(np.max(np.unique(events[:,2])))#Resp trigger is the last source in each trial
    centering_id = {'stimulus/0':1}#trigger 1 = stimulus
    resp_id = {'response/0':resp_trigger}#Response is defined as the last trigger in a sequence of events

    # Data reading
    montage = simulations.sim_info().get_montage()
    epoch_data, _ = hmp.io.read_mne_raw([files[0][0]], centering_id=centering_id, 
                event_id=resp_id, events_provided=[events],
                montage=montage, 
                preprocessing_fn=preprocessing_fn,
                epoching_kwargs={'tmin': -.2, 'tmax': EPOCH_TMAX, 'baseline': (None, 0)})

    return epoch_data, events

def run(iteration, amplitude, mstep):
    assert mstep in hmp.models.EventModel.TIME_MSTEPS, (f"Unsupported M-step: {mstep}")
    path_to_res = 'distribution_results_mstep/%s/%s' % (amplitude, mstep)
    os.makedirs(path_to_res, exist_ok=True)
    outfile = path_to_res+'/results_%s_%s.nc'%(version,iteration)
    
    if os.path.exists(outfile):
        print(f"Skipping {iteration}")
        return
    rng = np.random.default_rng(seed=iteration)#Setting seeed for reproducibility
    name_sources = simulations.available_sources()[rng.choice(source_index,n_events+1)]
    #Possible combinations
    random_means_list = rng.uniform(1,500,n_events+1) 
    random_means_list += loc_ms
    
    results = xr.Dataset(data_vars=dict(
                means = ('stage', random_means_list),
                names = ('event', name_sources[:-1]),
                test_n_events = ('all_combination', np.zeros(len(all_combinations))*np.nan),
                loglikelihood = ('all_combination', np.zeros(len(all_combinations))*np.nan),
                time = ('all_combination', np.zeros(len(all_combinations))*np.nan),
                hit = (['all_combination', 'event'], np.zeros((len(all_combinations), n_events))*np.nan),
                false_alarm = ('all_combination', np.zeros(len(all_combinations))*np.nan),
                true_trial_times = (['all_combination','trial','stage'], 
                                    np.zeros((len(all_combinations), n_trials, n_events+1))*np.nan),
                test_trial_times = (['all_combination','trial','stage'],
                                    np.zeros((len(all_combinations), n_trials, n_events+1))*np.nan),
                gen_mags = (['all_combination','event', 'component'], 
                            np.zeros((len(all_combinations), n_events, n_comp))*np.nan),
                recov_mags = (['all_combination','event', 'component'], 
                              np.zeros((len(all_combinations), n_events, n_comp))*np.nan),
                **{score: (['all_combination', 'criterion'],
                           np.zeros((len(all_combinations), len(criteria)))*np.nan)
                   for score in scores},
                **{name: (['all_combination', 'est_event'],
                          np.zeros((len(all_combinations), MAX_EST_EVENTS))*np.nan)
                   for name in event_flags},
            ),
            coords=dict(criterion = ('criterion', criteria),
                        gen_d = ('all_combination',
                             np.repeat(np.array(distributions)[:,0],len(distributions))),
                       gen_shape = ('all_combination', 
                            [float(x) for x in np.repeat(np.array(distributions)[:,1],len(distributions))]),
                        test_d = ('all_combination',
                            np.reshape(np.repeat([np.array(distributions)[:,0]],
                            len(distributions),axis=0),(len(distributions)*len(distributions)))),
                        test_shape = ('all_combination',
                            [float(x) for x in np.reshape(np.repeat([np.array(distributions)[:,1]],
                            len(distributions),axis=0),(len(distributions)*len(distributions)))])),

            attrs = dict(amplitude=amplitude,
                         mstep = mstep,
                         n_events=n_events,
                         sfreq=sfreq,
                         n_comp=n_comp,
                         event_width=event_width,
                         n_trials=n_trials,
                         seed=iteration))

    for i_true, true_combination in enumerate(distributions):
        # Read dist specific functions
        distribution, shape = true_combination
        match distribution:
            case 'gamma':
                from scipy.stats import gamma as sp_dist
                dist = Gamma(shape)
            case 'wald':
                from scipy.stats import invgauss as sp_dist
                dist = Wald(shape)
            case 'weibull':
                from scipy.stats import weibull_min as sp_dist
                dist = Weibull(shape)
            case _:
                raise ValueError(f'Unknown Distribution {distribution}')  
        
        scale_to_mean, mean_to_scale = dist.scale_to_mean,dist.mean_to_scale
        # Function used to generate the data
        scales = [mean_to_scale(x_sc - locations[i]) for i, x_sc in 
                     enumerate(random_means_list)]
        sources = []
        for source in range(len(name_sources)):
            sources.append([name_sources[source], frequency, amplitude, \
                      sp_dist(shape, scale=scales[source], loc=locations[source])])
        epoch_data, events = simulate(sources, random_means_list, true_combination, iteration, amplitude)
        if np.sum(np.isnan(epoch_data.epoch.response_time)) != 0:
            continue

        hmp_data = hmp.basedata.default(epoch_data, n_comp=n_comp,
                                        duration_id = 'response_time')
        pdata = hmp.patterndata.PatternData.from_basedata(hmp_data)
        model = hmp.models.EventModel(n_events=n_events, distribution=dist)
        random_source_times, true_pars, true_magnitudes, _ = \
                simulations.simulated_times_and_parameters(events, model, pdata)
        
        # Fixing true parameter in model
        model.time_pars = np.array([true_pars])
        model.channel_pars = np.array([true_magnitudes])
        # Ground truth
        true_loglikelihood, true_estimates = model.transform(pdata)
        true_topos = hmp.utils.event_channels(epoch_data, true_estimates, mean=True)

        for i_test, test_combination in enumerate(distributions):
            # Row of this combination, still correct if a previous simulation was skipped
            j = i_true * len(distributions) + i_test
            test_distribution, test_shape = test_combination
            match test_distribution:
                case 'gamma':
                    test_dist = Gamma(test_shape)
                case 'wald':
                    test_dist = Wald(test_shape)
                case 'weibull':
                    test_dist = Weibull(test_shape)
            
            print((true_combination, test_combination, random_means_list, iteration))
            results.true_trial_times.loc[j] = random_source_times
            results.gen_mags.loc[j] = true_magnitudes
            # Estimating an HMP model
            model_test = hmp.models.CumulativeMethod(distribution=test_dist, time_mstep=mstep)
            try:
                lkh, estimates = model_test.fit_transform(pdata, verbose=True)
            except Exception as error:
                print(f"FIT FAILED ({mstep}, {true_combination}, {test_combination}): {error!r}")
                continue
            if model_test._fitted:
                
                test_topos = hmp.utils.event_channels(epoch_data, estimates, mean=True)


                # (event, channel), also valid when only one event is estimated
                true_t = true_topos.isel(group=0).transpose('event', 'channel')
                test_t = test_topos.isel(group=0).transpose('event', 'channel')
                corresponding_index_event, correct_event_capture = \
                    simulations.classification_true(true_t, test_t)

                # Hallucination metric on the final model: one bool per event, in event order
                final_model = model_test.submodels[-1]
                flags = flag_hallucinations(update_summary(event_update(final_model, pdata)))
                metric_ghosts = flags.sort_values('event').hallucinated.values
                for criterion, ghosts in zip(criteria, [None, metric_ghosts]):
                    values = tpr_ppv(true_t, test_t, ghosts=ghosts)
                    for score, value in zip(scores, values):
                        results[score].loc[dict(all_combination=j, criterion=criterion)] = value

                # For each estimated event: which events each criterion flags, and the metric's own values
                _, _, classif = classification_with_null(true_t, test_t, return_classif=True)
                metric_rows = flags.sort_values('event')
                per_event = {'ghost_null': classif == 0,  # closest to the null event
                             'ghost_metric': metric_ghosts,
                             'metric_diff_median': metric_rows.diff_median.values,
                             'metric_diff_median_ref': metric_rows.diff_median_ref.values}
                n_saved = min(len(test_t), MAX_EST_EVENTS)
                for name, values in per_event.items():
                    results[name].loc[dict(all_combination=j, est_event=np.arange(n_saved))] = \
                        np.asarray(values, dtype=float)[:n_saved]

                n_events_iter = model_test.submodels[-1].n_events
                results.test_n_events.loc[j] = n_events_iter
                results.loglikelihood.loc[j] = lkh[0]
                results.false_alarm.loc[j] = np.max(n_events_iter - len(correct_event_capture),0)
                test_times = hmp.utils.event_times(estimates, duration=True, add_rt=True).values
                if len(correct_event_capture) > 0:
                   index = np.hstack((correct_event_capture,-1))
                   results.hit.loc[j,correct_event_capture] = correct_event_capture
                   results.test_trial_times.loc[j,:, index] = \
                   np.hstack([test_times[:,corresponding_index_event], test_times[:,-1][np.newaxis].T])

                   results.recov_mags.loc[j, correct_event_capture] = model_test.submodels[-1].channel_pars[0, corresponding_index_event]
    results.to_netcdf(outfile)

if __name__ == "__main__":
    iteration = int(os.environ["SLURM_ARRAY_TASK_ID"])
    for amplitude in AMPLITUDES:
        for mstep in MSTEPS:
            run(iteration, amplitude, mstep)