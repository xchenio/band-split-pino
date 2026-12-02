"""Select training labels and generate a fixed corruption for stress tests."""
import numpy as np
from scripts.training_utils import digest


def observations(clean,condition,noise_fraction=.1,noise_seed=2026100810):
    columns=[0,len(clean['times'])-1] if condition in ('sparse','noisy_sparse') else list(range(len(clean['times'])))
    # Corruption amplitude uses ONLY selected observed training times, never omitted labels.
    noisy=np.array(clean['train_y'][:,columns],copy=True,dtype=float)
    sigma=noise_fraction*float(np.sqrt(np.mean(noisy[:,1:]**2)))
    noise=np.random.default_rng(noise_seed).normal(0.,sigma,size=noisy[:,1:].shape)
    if condition in ('noisy_dense','noisy_sparse'):noisy[:,1:]+=noise
    a=dict(train_x=clean['train_x'],train_y=noisy,val_x=clean['val_x'],val_y=clean['val_y'],
           times=[clean['times'][i] for i in columns],val_times=clean['times'],grid256=clean['grid256'])
    return a,dict(observation_columns=columns,noise_sigma=sigma if condition.startswith('noisy') else 0.,
                  noise_seed=noise_seed,input_noise=False,initial_label_noise=False,
                  observation_sha256=digest(a['train_y'].tolist()))
