"""TT, TE and EE networks of an isitide run, learnt as functions of ell theta_* so that the acoustic peaks line up.

Usage: python camb/training_cmb_isitide.py <root_dir> <prepared_dir> <engine_dir> <out_dir> <spectrum>
<root_dir> holds the samples, <prepared_dir> test_samples.json, and <engine_dir> the finalized thetastar network.
The network learns ln(D_ell / (A_s exp(-2 tau))), or TE / sqrt(TT EE), on the principal components weighted by a CMB-SPA-like
experiment, after a linear fit in the inputs. Then run camb/finalize_capse.py; TE needs TT and EE next to it.
"""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxace
import numpy as np
import optax
from scipy.interpolate import CubicSpline

jax.config.update('jax_enable_x64', True)

STANDARD = ['ln10As', 'ns', 'H0', 'ombh2', 'omch2_early', 'tau', 'w0', 'wa']  # the input order of camb/training_capse.jl
LMAX = 9500
ELL = np.arange(2., LMAX + 1.)
THETA_FID = 0.01041
X_SCALE = 200.  # the grid in x = ell theta_* / THETA_FID is uniform in ln(1 + x / X_SCALE)


def load(root_dir):
    """{spectrum: (samples, ELL)}, the inputs (samples, names), the input names and the sample names, sorted."""
    paths = sorted(path for path in root_dir.iterdir() if path.is_dir())

    def read(path):
        return [np.load(path / f'{spectrum}.npy')[:ELL.size] for spectrum in ('TT', 'TE', 'EE')], json.loads((path / 'capse_dict.json').read_text())

    with ThreadPoolExecutor(16) as executor:
        loaded = list(executor.map(read, paths))
    names = [name for name in STANDARD if name in loaded[0][1]]
    names += sorted(set(loaded[0][1]) - set(names))
    inputs = np.array([[params[name] for name in names] for _, params in loaded])
    return {spectrum: np.stack([arrays[i] for arrays, _ in loaded]) for i, spectrum in enumerate(('TT', 'TE', 'EE'))}, inputs, names, [path.name for path in paths]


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


def fit(u, y, widths, steps, batch_size=512, learning_rate=3e-3):
    """Kernels and biases of a tanh network from *u* to *y*: Adam on the mean squared error, the learning rate following a cosine to 0."""
    sizes = [u.shape[1], *widths, y.shape[1]]
    keys = jax.random.split(jax.random.PRNGKey(0), len(sizes))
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
    args = parser.parse_args()
    leaf = args.out_dir / args.spectrum
    leaf.mkdir(parents=True)  # refuses to overwrite a network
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
    np.save(leaf / 'scales.npy', [THETA_FID, X_SCALE])
    shutil.copy(Path(__file__).with_name('postprocessing_cmb_isitide.py'), leaf / 'postprocessing.py')
    shutil.copytree(args.engine_dir / 'thetastar', leaf / 'thetastar', ignore=shutil.ignore_patterns('__pycache__'))
    # the targets
    log = args.spectrum != 'TE'
    if log:
        targets = np.log(spectra[args.spectrum]) - (inputs[:, 0] - 2. * inputs[:, 5] - 10. * np.log(10.))[:, None]
    else:
        targets = spectra['TE'] / np.sqrt(spectra['TT'] * spectra['EE'])
    theta = jaxace.load_trained_emulator(str(leaf / 'thetastar'))
    theta_names = json.loads((leaf / 'thetastar' / 'nn_setup.json').read_text())['emulator_description']['parameters'].split(', ')
    ratio = np.asarray(jax.vmap(theta.run_emulator)(jnp.asarray(inputs[:, [names.index(name) for name in theta_names]])))[:, 0] / THETA_FID
    u_grid = np.linspace(np.log1p(2. * ratio.min() / 1.01 / X_SCALE), np.log1p(LMAX * ratio.max() * 1.01 / X_SCALE), ELL.size)
    x = X_SCALE * np.expm1(u_grid)
    np.save(leaf / 'u.npy', u_grid)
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
    layers, forward = fit(u[~test], residual[~test] / scale, widths, args.steps)
    # one network from the inputs in [0, 1] to the targets on x: input scaling and PCA folded into the first and last layers
    decode = projection / weight
    exported = list(layers)
    exported[0] = (2. * layers[0][0], layers[0][1] - layers[0][0].sum(axis=0))
    exported[-1] = (exported[-1][0] @ decode * scale, exported[-1][1] @ decode * scale + mean - linear.sum(axis=0) @ decode)
    np.save(leaf / 'weights.npy', np.concatenate([array.ravel() for layer in exported for array in layer]))
    np.save(leaf / 'outminmax.npy', np.column_stack([np.zeros(ELL.size), np.ones(ELL.size)]))
    np.save(leaf / 'linear.npy', 2. * linear @ decode)
    shutil.copy(args.prepared_dir / 'test_samples.json', leaf / 'test_samples.json')
    error = ((targets - mean) * weight)[test] - (coefficients - residual + scale * np.asarray(forward(layers, jnp.asarray(u))))[test] @ projection
    chi2 = np.sum(error**2, axis=1)
    print(f'{args.spectrum}: {len(samples)} samples, held-out chi2 median {np.median(chi2):.2g}, 95% {np.percentile(chi2, 95):.2g}, worst {chi2.max():.2g}')


if __name__ == '__main__':
    main()
