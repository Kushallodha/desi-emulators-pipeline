"""Make a camb/training_capse*.jl output loadable by desilike's ACECosmology: input names, early_cdm and theta_star_range.

Usage: python camb/finalize_capse.py <save_dir> [--samples <root_dir>]
where <save_dir> holds one sub-directory per spectrum (TT, TE, EE, PP).
"""

import argparse
import json
from pathlib import Path

import numpy as np

DESILIKE_NAMES = {'ln10As': 'logA', 'ns': 'n_s', 'H0': 'H0', 'ombh2': 'omega_b', 'omch2': 'omega_cdm', 'tau': 'tau_reio',
                  'beta': 'beta', 'w0': 'w0_fld', 'wa': 'wa_fld', 'wp': 'wp', 'omch2_early': 'omega_cdm_early'}


def recorded_setting(samples_dir, key):
    """The *key* entry the generation recorded in every sample's derived.json, which must be the same in all (None if absent)."""
    settings = {json.dumps(json.loads((path / 'derived.json').read_text()).get(key), sort_keys=True)
                for path in samples_dir.iterdir() if path.is_dir()}
    if len(settings) != 1:
        raise ValueError(f'the samples in {samples_dir} differ in their {key}: {sorted(settings)}')
    return json.loads(settings.pop())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('save_dir', type=Path)
    parser.add_argument('--samples', type=Path, default=None, help="the generation's root_dir: early_cdm settings, theta_* band")
    args = parser.parse_args()
    theta_band = recorded_setting(args.samples, 'theta_band') if args.samples is not None else None
    for spectrum_dir in sorted(path for path in args.save_dir.iterdir() if (path / 'nn_setup.json').is_file()):
        spectrum = spectrum_dir.name
        nin = np.load(spectrum_dir / 'inminmax.npy').shape[0]
        setup = json.loads((spectrum_dir / 'nn_setup.json').read_text())
        description = dict(setup.get('emulator_description') or {})
        inputs = [DESILIKE_NAMES[name.strip()] for name in description['parameters'].split(',')]  # the training's input order
        if len(inputs) != nin:
            raise ValueError(f'{spectrum_dir}: {len(inputs)} input names for {nin} network inputs')
        if 'omega_cdm_early' in inputs:
            if args.samples is None:
                raise ValueError(f'{spectrum_dir}: an omch2_early input needs --samples (the early_cdm settings)')
            description['early_cdm'] = recorded_setting(args.samples, 'early_cdm')
        if theta_band is not None:
            description['theta_star_range'] = [value / 100. for value in theta_band['thetastar']]
        if {'w0_fld', 'wa_fld'} <= set(inputs):
            description['constraint'] = 'w0 + wa < 0'  # the generation drops the other draws
        aligned = (spectrum_dir / 'thetastar').is_dir()  # camb/training_cmb_isitide.py
        description.update(input=inputs, spectrum=spectrum,
                           representation='every ell, the network on ell theta_* / THETA_FID' if aligned
                           else 'dense low-ell plus Chebyshev-Lobatto nodes' if spectrum == 'EE' else 'Chebyshev-Lobatto nodes')
        setup['emulator_description'] = description
        (spectrum_dir / 'nn_setup.json').write_text(json.dumps(setup))
        print(f'{spectrum_dir}: inputs {inputs}')


if __name__ == '__main__':
    main()
