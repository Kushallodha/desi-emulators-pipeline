"""D_ell of the TT, TE and EE networks of camb/training_cmb_isitide.py, which copies this file next to each as postprocessing.py."""

import json
from pathlib import Path

import jax.numpy as jnp
import jaxace
import jaxcapse
import numpy as np

_DIR = Path(__file__).resolve().parent
_ELL, _MINMAX, _LINEAR, _U, (_THETA_FID, _X_SCALE) = (np.load(_DIR / f'{name}.npy') for name in ('l', 'inminmax', 'linear', 'u', 'scales'))
_THETA = jaxace.load_trained_emulator(str(_DIR / 'thetastar'))
_NAMES, _THETA_NAMES = (json.loads((path / 'nn_setup.json').read_text())['emulator_description']['parameters'].split(', ') for path in (_DIR, _DIR / 'thetastar'))
_THETA_INPUTS = np.array([_NAMES.index(name) for name in _THETA_NAMES])
if _DIR.name == 'TE':
    _TT, _EE = (jaxcapse.load_emulator(str(_DIR.parent / name)) for name in ('TT', 'EE'))


def postprocessing(input, Cl):
    """D_ell in muK^2 on l.npy, from the network output at x = ell theta_* / theta_fid, uniform in u = ln(1 + x / x_scale)."""
    target = Cl + (input - _MINMAX[:, 0]) / (_MINMAX[:, 1] - _MINMAX[:, 0]) @ _LINEAR  # the network learnt what the linear fit leaves
    theta_star = _THETA.run_emulator(input[_THETA_INPUTS])[0]
    t = (jnp.log1p(_ELL * theta_star / _THETA_FID / _X_SCALE) - _U[0]) / ((_U[-1] - _U[0]) / (_U.size - 1))
    i = jnp.clip(jnp.floor(t).astype(int), 1, _U.size - 3)
    t = t - i
    # 4-point Lagrange interpolation
    target = (-t * (t - 1.) * (t - 2.) / 6. * target[i - 1] + (t + 1.) * (t - 1.) * (t - 2.) / 2. * target[i]
              - (t + 1.) * t * (t - 2.) / 2. * target[i + 1] + (t + 1.) * t * (t - 1.) / 6. * target[i + 2])
    if _DIR.name == 'TE':
        return target * jnp.sqrt(_TT.get_Cl(input) * _EE.get_Cl(input))
    return jnp.exp(target + input[0] - 2. * input[5]) * 1e-10
