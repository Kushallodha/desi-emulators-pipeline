"""Training sets of the isitide leaves for camb/training_isitide.jl, plus test_samples.json, early_cdm.json and theta_band.json.

Usage: python camb/prepare_isitide.py <root_dir> <out_dir> [--pca_tolerance 2e-4] [--max_components 100] [--test_fraction 0.1] [--test_seed 0]
    [--n_workers 1]
where <root_dir> holds the samples and <root_dir>_grids the grids.
"""

import argparse
import concurrent.futures
import itertools
import json
import multiprocessing
import warnings
from pathlib import Path

import numpy as np

# isitide errors of points outside the model (no solution), as opposed to numerical failures; NO_ROOT: option B, before isitide
NO_ROOT = 'no positive omch2 for omch2_early'
UNPHYSICAL = ('becomes negative', 'w + wa > 0', NO_ROOT)
NO_H0 = 'no H0 for thetastar'  # a thetastar box: no H0 in the window (camb/isitide_thetastar.py)


def background_inputs(params):
    """H0, ombh2, omch2 (or omch2_early), then the varied model parameters (beta, w0, wa, ...) sorted: all the background depends on."""
    cdm = 'omch2_early' if 'omch2_early' in params else 'omch2'
    return ['H0', 'ombh2', cdm] + sorted(name for name in params if name not in ('ln10As', 'ns', 'tau', 'H0', 'ombh2', 'omch2', 'omch2_early'))


def load_samples(root_dir, names=None):
    """The samples of root_dir (or only those named in *names*), sorted by name."""
    samples = []
    for path in sorted(root_dir.iterdir()):
        if path.is_dir() and (names is None or path.name in names):  # not .dataset_metadata.json
            derived = json.loads((path / 'derived.json').read_text())
            params = json.loads((path / 'capse_dict.json').read_text())
            samples.append({'name': path.name, 'params': params, 'omch2': derived.get('omch2', params.get('omch2')),  # today's (derived with option B)
                            'early_cdm': derived.get('early_cdm'), 'omch2_early_isitide': derived.get('omch2_early_isitide'),
                            'rdrag': derived['rdrag'], 'sigma8': derived['sigma8'], 'thetastar': derived['thetastar'],
                            'theta_band': derived.get('theta_band'),
                            'pk_cb': np.load(path / 'pk_cb.npy'), 'background': np.load(path / 'background.npy')})
    return samples


def primordial(params, k):
    return np.exp(params['ln10As']) * 1e-10 * (k * params['H0'] / 100. / 0.05) ** (params['ns'] - 1.)


def no_wiggle(samples, z_pk, k_pk, n_workers=1):
    """pk_now per sample, (nz, nk): the filter is prepared once on the fiducial, then called per spectrum (as desilike's _bao_filter).
    With n_workers > 1, each of n_workers spawned processes filters a contiguous chunk of the samples with its own filter, prepared
    alike (the environment, OMP_NUM_THREADS included, is this process's): the result is the serial one."""
    if n_workers > 1 and len(samples) > 1:
        bounds = np.linspace(0, len(samples), min(n_workers, len(samples)) + 1).round().astype(int)
        chunks = [samples[start:stop] for start, stop in zip(bounds[:-1], bounds[1:])]
        with concurrent.futures.ProcessPoolExecutor(len(chunks), mp_context=multiprocessing.get_context('spawn')) as executor:
            return np.concatenate(list(executor.map(no_wiggle, chunks, itertools.repeat(z_pk), itertools.repeat(k_pk))))
    from cosmoprimo import PowerSpectrumInterpolator1D
    from cosmoprimo.bao_filter import PeakAveragePowerSpectrumBAOFilter
    from cosmoprimo.fiducial import DESI

    class PeakAverage(PeakAveragePowerSpectrumBAOFilter):
        """'peakaverage' with the point's r_drag from the generation (isitide's), not from its Eisenstein-Hu point cosmology."""
        point_rs_drag = None  # Mpc/h; None while the filter is built on the fiducial

        def rs_drag_ratio(self):
            if self.point_rs_drag is None:
                return super().rs_drag_ratio()
            return self.point_rs_drag / self.cosmo_fid.rs_drag

    fiducial = DESI().clone(engine='isitide')  # the fiducial CosmoprimoCosmology(engine='isitide') filters with
    bao_filter = PeakAverage(PowerSpectrumInterpolator1D(k_pk, fiducial.get_fourier().pk_interpolator(of='delta_cb')(k_pk, z=0.)),
                             cosmo=fiducial, cosmo_fid=fiducial)
    eisenstein_hu = DESI(engine='eisenstein_hu')
    pk_now = []
    for sample in samples:
        params = sample['params']
        h = params['H0'] / 100.
        point = eisenstein_hu.clone(h=h, omega_b=params['ombh2'], omega_cdm=sample['omch2'], logA=params['ln10As'], n_s=params['ns'])
        bao_filter.point_rs_drag = sample['rdrag'] * h  # Mpc/h, as cosmoprimo's rs_drag
        pk_now.append([bao_filter(PowerSpectrumInterpolator1D(k_pk, pk), cosmo=point).smooth_pk_interpolator()(k_pk) for pk in sample['pk_cb']])
    return np.array(pk_now)


def pca(targets, tolerance, max_components, n_folds=5, seed=0):
    """targets (samples, z, k) of ln P. The number of components is the smallest whose PCA reconstructs held-out samples to
    max |ln P_PCA - ln P| <= tolerance in every fold of an n_folds cross-validation (whole samples per fold, as their z rows are
    alike, so that each sample is held out once); returns the mean and projection of the PCA of all samples with that many components."""
    n_samples, n_k = targets.shape[0], targets.shape[-1]
    errors = np.zeros(max_components)  # worst held-out error over the folds, per number of components (inf: not available)
    for holdout in np.array_split(np.random.default_rng(seed).permutation(n_samples), min(n_folds, n_samples)):
        train_rows = np.delete(targets, holdout, axis=0).reshape(-1, n_k)
        mean = train_rows.mean(axis=0)
        residual = targets[holdout].reshape(-1, n_k) - mean
        fold_errors = np.full(max_components, np.inf)
        for index, vector in enumerate(np.linalg.svd(train_rows - mean, full_matrices=False)[2][:max_components]):
            residual -= np.outer(residual @ vector, vector)
            fold_errors[index] = np.max(np.abs(residual))
        errors = np.maximum(errors, fold_errors)
    met = np.flatnonzero(errors <= tolerance)
    if met.size:
        n_components = met[0] + 1
    else:
        n_components = int(np.sum(np.isfinite(errors)))
        warnings.warn(f'PCA: {n_components} components reconstruct the held-out samples to {errors[n_components - 1]:.2e} > {tolerance:.2e}')
    print(f'PCA: {n_components} components, worst held-out max |ln P_PCA - ln P| over {min(n_folds, n_samples)} folds = {errors[n_components - 1]:.2e}')
    rows = targets.reshape(-1, n_k)
    mean = rows.mean(axis=0)
    projection = np.linalg.svd(rows - mean, full_matrices=False)[2][:n_components].T  # (n_outputs, n_components): mean + projection @ output
    return mean, projection


def early_cdm_settings(samples, root_dir):
    """Option B: the samples' (single) early_cdm settings; reports the samples without today's omch2 for their omch2_early and
    isitide's own early dark matter against the sampled one, and warns about any other unphysical failure, which option B excludes."""
    settings = {json.dumps(sample['early_cdm'], sort_keys=True) for sample in samples}
    if len(settings) != 1:
        raise ValueError(f'the samples differ in their early_cdm settings: {sorted(settings)}')
    failed = [json.loads(path.read_text()) for path in sorted(Path(str(root_dir) + '_failed').glob('*.json'))]
    no_root = sum(NO_ROOT in entry['error'] for entry in failed)
    print(f'{len(failed)} failed samples, {no_root} without a positive omch2 for their omch2_early, '
          f"{sum(NO_H0 in entry['error'] for entry in failed)} without an H0 in the window for their thetastar")
    unphysical = [entry['error'] for entry in failed if NO_ROOT not in entry['error'] and any(text in entry['error'] for text in UNPHYSICAL)]
    if unphysical:
        warnings.warn(f'{len(unphysical)} failed samples have an unphysical isitide error, which sampling omch2_early should exclude: '
                      f'{sorted({error.strip().splitlines()[-1][-120:] for error in unphysical})}')
    relative = [sample['omch2_early_isitide'] / sample['params']['omch2_early'] - 1. for sample in samples]
    print(f"isitide's omch2_early / sampled - 1: max |.| = {np.max(np.abs(relative)):.1e}")
    return json.loads(settings.pop())


def theta_band_settings(samples):
    """A thetastar box: the samples' (single) band of thetastar and H0 window, None for an H0 box."""
    settings = {json.dumps(sample['theta_band'], sort_keys=True) for sample in samples}
    if len(settings) != 1:
        raise ValueError(f'the samples differ in their theta_band: {sorted(settings)}')
    return json.loads(settings.pop())


def write_leaf(leaf_dir, input_names, inputs, targets, row_samples, **arrays):
    bad = np.flatnonzero(~np.all(np.isfinite(targets), axis=1))
    if bad.size:
        raise ValueError(f'{leaf_dir.name}: non-finite targets in rows {bad[:10].tolist()} (of {len(targets)})')
    leaf_dir.mkdir(parents=True, exist_ok=True)
    (leaf_dir / 'inputs.json').write_text(json.dumps(input_names))
    (leaf_dir / 'samples.json').write_text(json.dumps(row_samples))
    np.save(leaf_dir / 'inputs.npy', inputs)
    np.save(leaf_dir / 'targets.npy', targets)
    for name, array in arrays.items():
        np.save(leaf_dir / f'{name}.npy', array)
    print(f'{leaf_dir}: {inputs.shape[0]} rows, inputs {input_names}, {targets.shape[1]} outputs')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root_dir', type=Path)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('--pca_tolerance', type=float, default=2e-4, help='held-out max |ln P_PCA - ln P| of the P(k) PCA')
    parser.add_argument('--max_components', type=int, default=100, help='at most this many P(k) PCA components')
    parser.add_argument('--test_fraction', type=float, default=0.1, help='fraction of the samples held out of the training')
    parser.add_argument('--test_seed', type=int, default=0, help='seed of the held-out samples')
    parser.add_argument('--n_workers', type=int, default=1, help='processes of the no-wiggle spectra (1: serial, in this process)')
    args = parser.parse_args()
    if args.n_workers < 1:
        parser.error(f'--n_workers must be >= 1, got {args.n_workers}')
    grids_dir = Path(str(args.root_dir) + '_grids')
    z_pk, k_pk, z_bg = (np.load(grids_dir / f'{name}.npy') for name in ('z_pk', 'k_pk', 'z_bg'))
    samples = load_samples(args.root_dir)
    for sample in samples:
        if sample['pk_cb'].shape != (len(z_pk), len(k_pk)) or sample['background'].shape != (5, len(z_bg)):
            raise ValueError(f"sample shapes {sample['pk_cb'].shape}, {sample['background'].shape} do not match the grids in {grids_dir}")
    names = [sample['name'] for sample in samples]
    n_test = max(1, round(args.test_fraction * len(names)))
    if n_test >= len(names):
        raise ValueError(f'--test_fraction {args.test_fraction} holds out {n_test} of the {len(names)} samples')
    test_names = sorted(np.random.default_rng(args.test_seed).permutation(names)[:n_test].tolist())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'test_samples.json').write_text(json.dumps({'test_fraction': args.test_fraction, 'test_seed': args.test_seed, 'samples': test_names}))
    train = np.array([name not in test_names for name in names])
    print(f'{len(names)} samples, {n_test} held out (test_samples.json)')

    background_names = background_inputs(samples[0]['params'])
    pk_names, sigma8_names = ['z'] + background_names, ['ns'] + background_names
    pk_inputs = np.array([[z] + [sample['params'][name] for name in background_names] for sample in samples for z in z_pk])
    pk_samples = [name for name in names for z in z_pk]
    spectra = {'pk_cb': np.array([sample['pk_cb'] for sample in samples]), 'pk_now': no_wiggle(samples, z_pk, k_pk, args.n_workers)}
    for leaf, spectrum in spectra.items():
        targets = np.log(spectrum / np.array([primordial(sample['params'], k_pk) for sample in samples])[:, None, :])
        pca_mean, pca_projection = pca(targets[train], args.pca_tolerance, args.max_components)
        coefficients = (targets.reshape(-1, len(k_pk)) - pca_mean) @ pca_projection
        write_leaf(args.out_dir / leaf, pk_names, pk_inputs, coefficients, pk_samples, k=k_pk, pca_mean=pca_mean, pca_projection=pca_projection)

    background_values = np.array([[sample['params'][name] for name in background_names] for sample in samples])
    if z_bg[0] != 0.:
        raise ValueError(f'the background grid must start at z = 0, got {z_bg[0]}')
    omega_de_transform = 'log' if all(np.all(sample['background'][3] > 0.) for sample in samples) else 'linear'
    targets = []
    for sample in samples:
        efunc, comoving_distance, omega_cdm, omega_de, growth_rate = sample['background']
        omega_de = np.log(omega_de) if omega_de_transform == 'log' else omega_de
        targets.append(np.concatenate([np.log(efunc[1:]), np.log(comoving_distance[1:] / z_bg[1:]), omega_cdm, omega_de, growth_rate]))
    write_leaf(args.out_dir / 'background', background_names, background_values, np.array(targets), names, z=z_bg)
    (args.out_dir / 'background' / 'transforms.json').write_text(json.dumps({'Omega_de': omega_de_transform}))
    write_leaf(args.out_dir / 'rdrag', background_names, background_values, np.array([[sample['rdrag']] for sample in samples]), names)
    sigma8_inputs = np.array([[sample['params'][name] for name in sigma8_names] for sample in samples])
    ln10As = [sample['params']['ln10As'] for sample in samples]
    write_leaf(args.out_dir / 'sigma8', sigma8_names, sigma8_inputs,
               np.log([[sample['sigma8'] / (np.exp(sample['params']['ln10As']) * 1e-10)**0.5] for sample in samples]), names,
               ln10As_minmax=np.array([[min(ln10As), max(ln10As)]]))
    write_leaf(args.out_dir / 'thetastar', background_names, background_values, np.array([[sample['thetastar'] / 100.] for sample in samples]), names)
    if 'omch2_early' in background_names:  # option B
        (args.out_dir / 'early_cdm.json').write_text(json.dumps(early_cdm_settings(samples, args.root_dir)))
    theta_band = theta_band_settings(samples)
    if theta_band is not None:
        (args.out_dir / 'theta_band.json').write_text(json.dumps(theta_band))


if __name__ == '__main__':
    main()
