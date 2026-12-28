"""Make the camb/training_isitide.jl leaves loadable by desilike's ACECosmology, as custom leaves of one engine directory.

Usage: python camb/finalize_isitide.py <prepared_dir> <engine_dir>
where <engine_dir> holds the trained pk_cb, pk_now, background, rdrag, sigma8 and thetastar (e.g. <base_dir>/isitide_model1).
"""

import argparse
import json
from pathlib import Path

import numpy as np

DESILIKE_NAMES = {'z': 'z', 'ln10As': 'logA', 'ns': 'n_s', 'H0': 'H0', 'ombh2': 'omega_b', 'omch2': 'omega_cdm', 'beta': 'beta',
                  'w0': 'w0_fld', 'wa': 'wa_fld', 'wp': 'wp', 'omch2_early': 'omega_cdm_early'}

PK_PREPROCESSING = '''def preprocessing(input_params):
    """Drops logA and n_s, which the postprocessing restores exactly."""
    return input_params[2:]
'''
PK_POSTPROCESSING = '''import jax.numpy as jnp


def postprocessing(input_params, output, D, emu):
    """P_cb in (Mpc/h)^3 on emu.k_grid (h/Mpc); the network gives ln[P / (A_s (k h / 0.05)^(n_s - 1))]."""
    logA, n_s, H0 = input_params[0], input_params[1], input_params[2]
    return jnp.exp(logA) * 1e-10 * (emu.k_grid * H0 / 100. / 0.05) ** (n_s - 1.) * jnp.exp(output)
'''
BACKGROUND_POSTPROCESSING = '''import os

import jax.numpy as jnp
import numpy as np

_Z = np.load(os.path.join(os.path.dirname(__file__), 'z.npy'))


def postprocessing(input_params, output, emu):
    """E, D_M (Mpc/h), Omega_cdm, Omega_de, f on z.npy, row after row. The network gives ln E and ln(D_M / z) above z = 0
    (E = 1 and D_M = 0 at z = 0), then Omega_cdm, OMEGA_DE_TRANSFORM Omega_de and f."""
    n_z = _Z.size
    ln_efunc, ln_distance_over_z = output[:n_z - 1], output[n_z - 1:2 * n_z - 2]
    omega_cdm, omega_de, growth_rate = jnp.reshape(output[2 * n_z - 2:], (3, n_z))
    return jnp.concatenate([jnp.ones(1), jnp.exp(ln_efunc), jnp.zeros(1), jnp.exp(ln_distance_over_z) * _Z[1:],
                            omega_cdm, OMEGA_DE_INVERSE, growth_rate])
'''
RDRAG_POSTPROCESSING = '''def postprocessing(input_params, output, emu):
    """r_drag in Mpc/h (cosmoprimo's rs_drag); the network gives it in Mpc."""
    return output * input_params[0] / 100.
'''
SIGMA8_POSTPROCESSING = '''import jax.numpy as jnp


def postprocessing(input_params, output, emu):
    """sigma8 (total matter, z = 0); the network gives ln[sigma8 / sqrt(A_s)]."""
    return jnp.exp(output) * jnp.sqrt(jnp.exp(input_params[0]) * 1e-10)
'''
THETASTAR_POSTPROCESSING = '''def postprocessing(input_params, output, emu):
    """theta_* in radians, as the network gives it."""
    return output
'''
BACKGROUND_OUTPUTS = ['background.efunc', 'background.comoving_transverse_distance', 'background.Omega_cdm', 'background.Omega_de',
                      'background.growth_rate']
LEAVES = {
    'pk_cb': dict(output=['fourier.pk.delta_cb.delta_cb'], files=['k', 'pca_mean', 'pca_projection'],
                  preprocessing=PK_PREPROCESSING, postprocessing=PK_POSTPROCESSING),
    'pk_now': dict(output=['fourier.pk_now.delta_cb.delta_cb'], files=['k', 'pca_mean', 'pca_projection'],
                   preprocessing=PK_PREPROCESSING, postprocessing=PK_POSTPROCESSING),
    'background': dict(output=BACKGROUND_OUTPUTS, files=['z'], postprocessing=BACKGROUND_POSTPROCESSING),
    'rdrag': dict(output=['thermodynamics.rs_drag'], files=[], postprocessing=RDRAG_POSTPROCESSING),
    'sigma8': dict(output=['params.sigma8'], files=['ln10As_minmax'], postprocessing=SIGMA8_POSTPROCESSING),
    'thetastar': dict(output=['params.theta_star'], files=[], postprocessing=THETASTAR_POSTPROCESSING),
}


def add_ignored_input(leaf_dir, minmax):
    """Prepends an input to the network with zero weights into its first layer (row 0 of the (inputs, neurons) kernel, the first
    entries of weights.npy), so that the output does not depend on it, and its range *minmax* (1, 2) to inminmax.npy."""
    setup = json.loads((leaf_dir / 'nn_setup.json').read_text())
    weights = np.load(leaf_dir / 'weights.npy')
    np.save(leaf_dir / 'weights.npy', np.concatenate([np.zeros(setup['layers']['layer_1']['n_neurons']), weights]))
    np.save(leaf_dir / 'inminmax.npy', np.concatenate([minmax, np.load(leaf_dir / 'inminmax.npy')]))
    setup['n_input_features'] += 1
    (leaf_dir / 'nn_setup.json').write_text(json.dumps(setup))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('prepared_dir', type=Path)
    parser.add_argument('engine_dir', type=Path)
    args = parser.parse_args()
    omega_de_transform = json.loads((args.prepared_dir / 'background' / 'transforms.json').read_text())['Omega_de']
    early_cdm_path = args.prepared_dir / 'early_cdm.json'
    early_cdm = json.loads(early_cdm_path.read_text()) if early_cdm_path.is_file() else None
    theta_band_path = args.prepared_dir / 'theta_band.json'
    theta_band = json.loads(theta_band_path.read_text()) if theta_band_path.is_file() else None
    for leaf, spec in LEAVES.items():
        prepared, trained = args.prepared_dir / leaf, args.engine_dir / leaf
        network_input = [DESILIKE_NAMES[name] for name in json.loads((prepared / 'inputs.json').read_text())]
        for name in spec['files']:
            if not np.array_equal(np.load(trained / f'{name}.npy'), np.load(prepared / f'{name}.npy')):
                raise ValueError(f'{trained}/{name}.npy (saved with the weights) differs from {prepared}/{name}.npy: prepare was rerun after training')
        if leaf == 'sigma8':
            n_rows = len(np.load(trained / 'inminmax.npy'))
            if n_rows == len(network_input):  # as trained; a rerun finds logA already added
                add_ignored_input(trained, np.load(trained / 'ln10As_minmax.npy'))
            elif n_rows != len(network_input) + 1:
                raise ValueError(f'{trained}: {n_rows} network inputs for the prepared {network_input}')
            network_input = ['logA'] + network_input
        if 'preprocessing' in spec:
            (trained / 'preprocessing.py').write_text(spec['preprocessing'])
        postprocessing = spec['postprocessing']
        if leaf == 'background':
            postprocessing = postprocessing.replace('OMEGA_DE_TRANSFORM', 'ln' if omega_de_transform == 'log' else 'linear').replace(
                'OMEGA_DE_INVERSE', 'jnp.exp(omega_de)' if omega_de_transform == 'log' else 'omega_de')
        (trained / 'postprocessing.py').write_text(postprocessing)
        setup = json.loads((trained / 'nn_setup.json').read_text())
        description = dict(setup.get('emulator_description') or {})
        if leaf.startswith('pk'):
            description.update(input=['z', 'logA', 'n_s'] + network_input[1:], network_input=network_input, growth=False)
        else:
            description.update(input=network_input)
        description['output'] = spec['output']
        if 'omega_cdm_early' in network_input:
            if early_cdm is None:
                raise ValueError(f'{prepared}: omch2_early is an input, but {early_cdm_path} is missing (rerun camb/prepare_isitide.py)')
            description['early_cdm'] = early_cdm
        if {'w0_fld', 'wa_fld'} <= set(network_input):
            description['linear_constraints'] = [{'coefficients': {'w0_fld': 1., 'wa_fld': 1.}, 'bound': 0.}]  # the generation drops the other draws
        if theta_band is not None:
            description['theta_star_range'] = [value / 100. for value in theta_band['thetastar']]
        setup['emulator_description'] = description
        (trained / 'nn_setup.json').write_text(json.dumps(setup))
        print(f'{trained}: input {description["input"]}, output {description["output"]}')


if __name__ == '__main__':
    main()
