"""Capse-style CMB networks of an isitide run with the acoustic peaks aligned: TT, TE, EE as functions of x = ell theta_* / THETA_FID.

Usage: python camb/training_cmb_isitide.py <root_dir> <prepared_dir> <engine_dir> <out_dir> <spectrum>
with the samples in <root_dir>, prepare's held-out samples in <prepared_dir>/test_samples.json, and the finalized thetastar leaf in
<engine_dir>. theta_* is that network's, in training as in the postprocessing, so its own error cancels.
Targets: ln(D_ell / (A_s exp(-2 tau))) for TT and EE, TE / sqrt(TT EE) for TE. They are weighted by the information per multipole of a
CMB-SPA-like experiment and projected on their principal components; the network learns what a linear fit in the inputs leaves.
<out_dir>/<spectrum> then needs camb/finalize_capse.py; TE reads TT and EE next to it. PP stays with camb/training_capse.jl.
"""

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.interpolate import CubicSpline

jax.config.update('jax_enable_x64', True)

STANDARD = ['ln10As', 'ns', 'H0', 'ombh2', 'omch2_early', 'tau', 'w0', 'wa']  # the input order of camb/training_capse.jl
LMAX = 9500
ELL = np.arange(2., LMAX + 1.)
THETA_FID = 0.01041
X_SCALE = 200.  # the x grid is uniform in ln(1 + x / X_SCALE)

POSTPROCESSING = '''import json
import os

import jax.numpy as jnp
import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
SPECTRUM = 'SPECTRUM_NAME'
THETA_FID, X_SCALE = THETA_FID_VALUE, X_SCALE_VALUE
_ELL = np.load(os.path.join(_DIR, 'l.npy'))


def _load_theta():
    """The thetastar leaf: its layers, input and output ranges, and its inputs among this network's."""
    with open(os.path.join(_DIR, 'nn_setup.json')) as file:
        names = [name.strip() for name in json.load(file)['emulator_description']['parameters'].split(',')]
    root = os.path.join(_DIR, 'thetastar')
    with open(os.path.join(root, 'nn_setup.json')) as file:
        setup = json.load(file)
    weights = np.load(os.path.join(root, 'weights.npy'))
    sizes = [setup['n_input_features']] + [setup['layers'][f'layer_{i + 1}']['n_neurons'] for i in range(setup['n_hidden_layers'])] + [1]
    layers, start = [], 0
    for nin, nout in zip(sizes[:-1], sizes[1:]):
        layers.append((weights[start:start + nin * nout].reshape(nin, nout), weights[start + nin * nout:start + (nin + 1) * nout]))
        start += (nin + 1) * nout
    index = [names.index(name.strip()) for name in setup['emulator_description']['parameters'].split(',')]
    return layers, np.load(os.path.join(root, 'inminmax.npy')), np.load(os.path.join(root, 'outminmax.npy')), index


def theta_star(input):
    """theta_* of the thetastar leaf, in radians."""
    layers, inminmax, outminmax, index = _THETA
    values = (input[..., np.array(index)] - inminmax[:, 0]) / (inminmax[:, 1] - inminmax[:, 0])
    for i, (kernel, bias) in enumerate(layers):
        values = values @ kernel + bias
        values = jnp.tanh(values) if i < len(layers) - 1 else values
    return values[..., 0] * (outminmax[0, 1] - outminmax[0, 0]) + outminmax[0, 0]


_THETA = _load_theta()
_MINMAX = np.load(os.path.join(_DIR, 'inminmax.npy'))
_U = np.log1p(np.load(os.path.join(_DIR, 'x.npy')) / X_SCALE)
_LINEAR = np.load(os.path.join(_DIR, 'linear.npy'))
if SPECTRUM == 'TE':
    import jaxcapse
    _TT, _EE = (jaxcapse.load_emulator(os.path.join(_DIR, '..', name)) for name in ('TT', 'EE'))


def postprocessing(input, Cl):
    """D_ell in muK^2 on l.npy, from the network output on x.npy (4-point Lagrange interpolation at x = ell theta_* / THETA_FID)."""
    target = Cl + (input - _MINMAX[:, 0]) / (_MINMAX[:, 1] - _MINMAX[:, 0]) @ _LINEAR  # the network learnt what the linear fit leaves
    t = (jnp.log1p(_ELL * theta_star(input) / THETA_FID / X_SCALE) - _U[0]) / ((_U[-1] - _U[0]) / (_U.size - 1))
    i = jnp.clip(jnp.floor(t).astype(int), 1, _U.size - 3)
    t = t - i
    target = (-t * (t - 1.) * (t - 2.) / 6. * target[i - 1] + (t + 1.) * (t - 1.) * (t - 2.) / 2. * target[i]
              - (t + 1.) * t * (t - 2.) / 2. * target[i + 1] + (t + 1.) * t * (t - 1.) / 6. * target[i + 2])
    if SPECTRUM == 'TE':
        return target * jnp.sqrt(_TT.get_Cl(input) * _EE.get_Cl(input))
    return jnp.exp(target + input[0] - 2. * input[5]) * 1e-10
'''


def load(root_dir, spectra=('TT', 'TE', 'EE')):
    """{spectrum: (samples, ELL)}, the inputs (samples, names), the input names and the sample names, sorted."""
    paths = sorted(path for path in root_dir.iterdir() if path.is_dir())

    def read(path):
        return [np.load(path / f'{spectrum}.npy')[:ELL.size] for spectrum in spectra], json.loads((path / 'capse_dict.json').read_text())

    with ThreadPoolExecutor(16) as executor:
        loaded = list(executor.map(read, paths))
    names = [name for name in STANDARD if name in loaded[0][1]]
    names += sorted(set(loaded[0][1]) - set(names))
    inputs = np.array([[params[name] for name in names] for _, params in loaded])
    return {spectrum: np.stack([arrays[i] for arrays, _ in loaded]) for i, spectrum in enumerate(spectra)}, inputs, names, [path.name for path in paths]


def information(spectrum, reference):
    """Square root of the Gaussian information per multipole of a CMB-SPA-like experiment (f_sky 0.4, 10 muK-arcmin, 1.4 arcmin beam) on the
    targets of *spectrum* at the *reference* spectra, at least 0.05 of its maximum."""
    arcmin = np.pi / 180. / 60.
    noise = (10. * arcmin)**2 * np.exp(ELL * (ELL + 1.) * (1.4 * arcmin)**2 / (8. * np.log(2.))) * ELL * (ELL + 1.) / (2. * np.pi)
    modes = 0.4 * (2. * ELL + 1.)
    if spectrum == 'TE':
        tt, te, ee = (reference[name] for name in ('TT', 'TE', 'EE'))
        weight = np.sqrt(modes * tt * ee / ((tt + noise) * (ee + 2. * noise) + te**2))
    else:
        weight = np.sqrt(modes / 2.) * reference[spectrum] / (reference[spectrum] + noise * (1. if spectrum == 'TT' else 2.))
    return np.maximum(weight, 0.05 * weight.max())


def aligned(targets, ratio, x, log):
    """The *targets* (samples, ELL) at ell = x / ratio: their splines, continued smoothly (in ln ell if *log*) beyond LMAX."""
    out = np.empty((len(targets), x.size))
    for i, (row, r) in enumerate(zip(targets, ratio)):
        spline, ell = CubicSpline(ELL, row), x / r
        low, slope = ell <= LMAX, float(spline(LMAX, 1))
        out[i, low] = spline(ell[low])
        out[i, ~low] = row[-1] + (slope * LMAX * np.log(ell[~low] / LMAX) if log else -500. * slope * np.expm1(-(ell[~low] - LMAX) / 500.))
    return out


def fit(u, y, widths, steps, batch_size, learning_rate, seed=0):
    """Kernels and biases of a tanh network from *u* to *y*: Adam on the mean squared error, the learning rate following a cosine to 0."""
    sizes = [u.shape[1], *widths, y.shape[1]]
    keys = jax.random.split(jax.random.PRNGKey(seed), len(sizes))
    params = [(jax.nn.initializers.glorot_normal()(key, (nin, nout), 'f8'), jax.random.uniform(key, nout, 'f8', -1., 1.)) for key, nin, nout in zip(keys, sizes[:-1], sizes[1:])]
    u, y = jnp.asarray(u), jnp.asarray(y)

    def forward(params, u):
        for kernel, bias in params[:-1]:
            u = jnp.tanh(u @ kernel + bias)
        return u @ params[-1][0] + params[-1][1]

    optimizer = optax.adam(optax.cosine_decay_schedule(learning_rate, steps))

    @jax.jit
    def run(params, state, key):
        def step(carry, key):
            params, state = carry
            index = jax.random.randint(key, (batch_size,), 0, len(u))
            gradient = jax.grad(lambda params: jnp.mean((forward(params, u[index]) - y[index])**2))(params)
            updates, state = optimizer.update(gradient, state)
            return (optax.apply_updates(params, updates), state), None
        return jax.lax.scan(step, (params, state), jax.random.split(key, 1000))[0]

    state = optimizer.init(params)
    for key in jax.random.split(keys[-1], steps // 1000):
        params, state = run(params, state, key)
    return [(np.asarray(kernel), np.asarray(bias)) for kernel, bias in params], forward


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root_dir', type=Path)
    parser.add_argument('prepared_dir', type=Path)
    parser.add_argument('engine_dir', type=Path)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('spectrum', choices=['TT', 'TE', 'EE'])
    parser.add_argument('--n_pca', type=int, default=128)
    parser.add_argument('--widths', default='128,128,128')
    parser.add_argument('--steps', type=int, default=40000)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--learning_rate', type=float, default=3e-3)
    args = parser.parse_args()
    leaf = args.out_dir / args.spectrum
    leaf.mkdir(parents=True)  # refuses to overwrite a network
    start = time.time()
    spectra, inputs, names, samples = load(args.root_dir)
    held_out = json.loads((args.prepared_dir / 'test_samples.json').read_text())['samples']
    test = np.isin(samples, held_out)
    if test.sum() != len(held_out):
        raise ValueError(f'{len(held_out) - test.sum()} held-out samples are not in {args.root_dir}')
    # what the postprocessing reads
    minmax = np.stack([inputs.min(axis=0), inputs.max(axis=0)], axis=1)
    widths = [int(width) for width in args.widths.split(',')]
    setup = {'n_hidden_layers': len(widths), 'layers': {f'layer_{i + 1}': {'n_neurons': width, 'activation_function': 'tanh'} for i, width in enumerate(widths)},
             'n_input_features': len(names), 'n_output_features': ELL.size, 'emulator_description': {'parameters': ', '.join(names)}}
    (leaf / 'nn_setup.json').write_text(json.dumps(setup))
    np.save(leaf / 'inminmax.npy', minmax)
    np.save(leaf / 'l.npy', ELL)
    source = POSTPROCESSING.replace('SPECTRUM_NAME', args.spectrum).replace('THETA_FID_VALUE', repr(THETA_FID)).replace('X_SCALE_VALUE', repr(X_SCALE))
    (leaf / 'postprocessing.py').write_text(source)
    # the targets
    log = args.spectrum != 'TE'
    if log:
        targets = np.log(spectra[args.spectrum]) - (inputs[:, 0] - 2. * inputs[:, 5] - 10. * np.log(10.))[:, None]
    else:
        targets = spectra['TE'] / np.sqrt(spectra['TT'] * spectra['EE'])
    shutil.copytree(args.engine_dir / 'thetastar', leaf / 'thetastar', ignore=shutil.ignore_patterns('__pycache__'))
    scope = {'__file__': str(leaf / 'postprocessing.py')}
    exec(source.split('_THETA = ')[0], scope)  # theta_star as the postprocessing computes it
    scope['_THETA'] = scope['_load_theta']()
    ratio = np.asarray(scope['theta_star'](jnp.asarray(inputs))) / THETA_FID
    x = X_SCALE * np.expm1(np.linspace(np.log1p(2. * ratio.min() / 1.01 / X_SCALE), np.log1p(LMAX * ratio.max() * 1.01 / X_SCALE), ELL.size))
    np.save(leaf / 'x.npy', x)
    targets = aligned(targets, ratio, x, log)
    weight = np.interp(x, ELL, information(args.spectrum, {name: np.median(values, axis=0) for name, values in spectra.items()}))
    weight = weight * np.sqrt(np.gradient(x))  # x points are not multipoles: their information goes with their spacing
    # principal components of the weighted targets, then what a linear fit in the inputs leaves of them
    mean = targets[~test].mean(axis=0)
    projection = np.linalg.svd((targets[~test] - mean) * weight, full_matrices=False)[2][:args.n_pca]
    coefficients = ((targets - mean) * weight) @ projection.T
    u = 2. * (inputs - minmax[:, 0]) / (minmax[:, 1] - minmax[:, 0]) - 1.
    linear = np.linalg.lstsq(u[~test], coefficients[~test] - coefficients[~test].mean(axis=0), rcond=None)[0]
    residual = coefficients - u @ linear
    scale = residual[~test].std()
    layers, forward = fit(u[~test], residual[~test] / scale, widths, args.steps, args.batch_size, args.learning_rate)
    # one network from the inputs in [0, 1] to the targets on x: input scaling and PCA folded into the first and last layers
    decode = projection / weight
    exported = list(layers)
    exported[0] = (2. * layers[0][0], layers[0][1] - layers[0][0].sum(axis=0))
    exported[-1] = (exported[-1][0] @ decode * scale, exported[-1][1] @ decode * scale + mean - linear.sum(axis=0) @ decode)
    np.save(leaf / 'weights.npy', np.concatenate([array.ravel() for layer in exported for array in layer]))
    np.save(leaf / 'outminmax.npy', np.column_stack([np.zeros(ELL.size), np.ones(ELL.size)]))
    np.save(leaf / 'linear.npy', 2. * linear @ decode)
    shutil.copy(args.prepared_dir / 'test_samples.json', leaf / 'test_samples.json')
    # chi2 of the error per held-out sample, as the experiment of information() sees it
    truncated = np.sum((((targets - mean) * weight - coefficients @ projection)[test])**2, axis=1)
    for label, error in [('PCA alone', 0. * residual), ('linear fit', residual), ('network', residual - scale * np.asarray(forward(layers, jnp.asarray(u))))]:
        chi2 = truncated + np.sum(error[test]**2, axis=1)
        print(f'{args.spectrum} {label}: held-out chi2 median {np.median(chi2):.2g}, 95% {np.percentile(chi2, 95):.2g}, worst {chi2.max():.2g}', flush=True)
    print(f'{args.spectrum}: {len(samples)} samples, {time.time() - start:.0f} s', flush=True)


if __name__ == '__main__':
    main()
