"""Development split, observation selection and training-only normalization."""
import hashlib
import json
import numpy as np
SPLIT_SEED=2026101601
TIMES = [0., .05, .125, .25, .5]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _array_digest(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def split_ids(seed=SPLIT_SEED):
    """New split of exactly the previously consumed300 IDs, no fresh cases."""
    order = np.random.default_rng(seed).permutation(np.arange(200000, 200300))
    return dict(train_ids=np.sort(order[:100]).tolist(), val_ids=np.sort(order[100:]).tolist())


def observations(clean, condition):
    """Select training supervision before calculating any training statistic."""
    if condition not in ('dense', 'sparse'):
        raise ValueError('replication condition must be dense or sparse')
    if list(clean['times']) != TIMES:
        raise ValueError('original five-time observation grid required')
    columns = list(range(5)) if condition == 'dense' else [0, 4]
    # No omitted training-time values or development values enter reductions,
    # normalization, scale, hash proofs or any quantity used to fit the model.
    raw = np.array(clean['train_x'], dtype=float, copy=True)
    selected = np.array(clean['train_y'][:, columns], dtype=float, copy=True)
    if raw.ndim != 2 or selected.shape != (len(raw), len(columns), raw.shape[-1]):
        raise ValueError('selected training observation shape mismatch')
    if not np.isfinite(raw).all() or not np.isfinite(selected).all():
        raise ValueError('nonfinite selected training observations')
    norm = dict(mean=float(raw.mean()), std=float(raw.std()))
    scale = float(selected.std())
    if min(norm['std'], scale) <= 0:
        raise ValueError('degenerate selected training observations')
    normalized_x = (raw-norm['mean'])/norm['std']
    normalized_y = (selected-raw.mean(1)[:, None, None])/scale
    a = dict(train_x=raw, train_y=selected,
             val_x=np.array(clean['val_x'], dtype=float, copy=True),
             val_y=np.array(clean['val_y'], dtype=float, copy=True),
             times=[TIMES[i] for i in columns], val_times=TIMES.copy(),
             grid256=np.array(clean['grid256'], dtype=float, copy=True),
             train_ids=list(clean['train_ids']), val_ids=list(clean['val_ids']))
    proof = dict(input_normalization=norm, selected_target_scale=scale,
                 training_inputs_sha256=_array_digest(raw),
                 selected_targets_sha256=_array_digest(selected),
                 normalized_inputs_sha256=_array_digest(normalized_x),
                 normalized_targets_sha256=_array_digest(normalized_y))
    obs = dict(condition=condition, observation_columns=columns,
               observed_train_ids=list(clean['train_ids']),
               observation_times=a['times'], observation_sha256=_digest(selected.tolist()),
               input_normalization=norm, selected_target_scale=scale,
               normalization_proof=proof, normalization_sha256=_digest(proof),
               heldout_training_labels_accessed_for_stats=False,
               development_labels_accessed_for_training_stats=False,
               physical_cache_contains_all_five_labels=True,
               input_noise=False, initial_label_noise=False, noise_sigma=0.,
               policy='Only selected TRAIN labels determine target std, normalized loss targets and their proof hashes. Cached omitted labels are loaded/integrity-checked but are not fitted or summarized. Development labels remain evaluation-only.')
    return a, obs
