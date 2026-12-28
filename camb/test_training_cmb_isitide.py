"""camb/training_cmb_isitide.py on synthetic spectra: the finalized networks serve the spectra they were trained on, peaks aligned."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
NAMES = ['ln10As', 'ns', 'H0', 'ombh2', 'omch2_early', 'tau', 'w0', 'wa', 'beta']
LOW = np.array([2.98, 0.945, 54.5, 0.019, 0.113, 0.02, -1.8, -3., -0.9])
HIGH = np.array([3.14, 0.995, 77., 0.025, 0.126, 0.11, 0.35, 1.4, 1.])


def write_theta_leaf(path):
    """theta_* linear in H0 (small weights in tanh), over 0.01039 - 0.01043."""
    path.mkdir(parents=True)
    setup = {'n_hidden_layers': 1, 'layers': {'layer_1': {'n_neurons': 1, 'activation_function': 'tanh'}}, 'n_input_features': 1, 'n_output_features': 1,
             'emulator_description': {'parameters': 'H0'}}
    (path / 'nn_setup.json').write_text(json.dumps(setup))
    np.save(path / 'weights.npy', np.array([1e-3, 0., 1e3, 0.]))
    np.save(path / 'inminmax.npy', np.array([[54.5, 77.]]))
    np.save(path / 'outminmax.npy', np.array([[0.01039, 0.01043]]))
    (path / 'postprocessing.py').write_text('def postprocessing(input, output, emulator):\n    return output\n')


def test_networks_serve_the_aligned_spectra(tmp_path):
    import jaxcapse
    rng, ell = np.random.default_rng(0), np.arange(2., 10001.)
    write_theta_leaf(tmp_path / 'engine' / 'thetastar')
    truth, points = {'TT': [], 'TE': [], 'EE': []}, rng.uniform(LOW, HIGH, (60, 9))
    for i, point in enumerate(points):
        x = ell * (0.01039 + 0.00004 * (point[2] - 54.5) / 22.5) / 0.01041
        damping = np.exp(-x / 1500.)  # the wiggles fade before the last ell
        amplitude = np.exp(point[0] - 2. * point[5]) * 1e-10
        spectra = {'TT': 1e12 * amplitude * np.exp(damping * np.cos(x / 50.) - x / 3000. * (1. + point[8] / 10.)), 'EE': 1e10 * amplitude * np.exp(damping * np.sin(x / 50.) - x / 4000. + point[1])}
        spectra['TE'] = 0.5 * damping * np.cos(x / 50. + 1.) * (1. + point[8] / 10.) * np.sqrt(spectra['TT'] * spectra['EE'])
        path = tmp_path / 'samples' / f'{i:03d}'
        path.mkdir(parents=True)
        for name, values in spectra.items():
            np.save(path / f'{name}.npy', values)
            truth[name].append(values[:9499])
        (path / 'capse_dict.json').write_text(json.dumps(dict(zip(NAMES, point))))
        (path / 'derived.json').write_text(json.dumps({'early_cdm': {'z_e': 1100.}, 'theta_band': None}))
    (tmp_path / 'prepared').mkdir()
    (tmp_path / 'prepared' / 'test_samples.json').write_text(json.dumps({'samples': ['000', '001', '002']}))
    for spectrum in truth:
        subprocess.run([sys.executable, HERE / 'training_cmb_isitide.py', tmp_path / 'samples', tmp_path / 'prepared', tmp_path / 'engine', tmp_path / 'cmb', spectrum,
                        '--n_pca', '8', '--widths', '32', '--steps', '8000'], check=True)
    subprocess.run([sys.executable, HERE / 'finalize_capse.py', tmp_path / 'cmb', '--samples', tmp_path / 'samples'], check=True)
    for spectrum, values in truth.items():
        served = np.asarray(jaxcapse.load_emulator(str(tmp_path / 'cmb' / spectrum)).get_Cl_batch(points))
        np.testing.assert_allclose(served[:, :8500], np.array(values)[:, :8500], atol=1e-3 * np.abs(values).max())  # ell <= 8501, what CMB-SPA reads; unaligned peaks are off by ~3e-2
        description = json.loads((tmp_path / 'cmb' / spectrum / 'nn_setup.json').read_text())['emulator_description']
        assert description['constraint'] == 'w0 + wa < 0'
