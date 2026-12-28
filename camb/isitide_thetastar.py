"""H0 of a sample drawn in 100 theta_* (isitide's thetastar) instead of H0, for camb/data_generation_isitide.jl (option B)."""

import isitide
import numpy as np

NO_H0 = 'no H0 for thetastar'  # counted by camb/prepare_isitide.py
STEP = 0.5  # km/s/Mpc, the grid on which the H0 window is scanned for omch2 today


def solve_H0(thetastar, window, omch2_early, ombh2, omega_cdm_today, early_kwargs, **params):
    """H0 in *window* at which isitide's 100 theta_* is *thetastar*, omch2 following omega_cdm_today at every trial H0;
    *params*: the other isitide.set_params arguments (beta among them). Raises ValueError (NO_H0) when there is none."""
    def omch2(H0, xtol=1e-12):
        return omega_cdm_today(omch2_early, ombh2, H0 / 100., params['beta'], xtol=xtol, **early_kwargs)

    def has_root(H0):
        try:
            return omch2(H0, xtol=1e-2) > 0.
        except ValueError:
            return False

    feasible = [H0 for H0 in np.arange(window[0], window[1] + STEP / 2., STEP) if has_root(H0)]  # omch2 today exists on one run of H0
    if not feasible:
        raise ValueError(f'{NO_H0} = {thetastar:.6f}: no omch2 today for omch2_early = {omch2_early:.6g} in the H0 window [{window[0]:g}, {window[1]:g}]')
    low, high = feasible[0], feasible[-1]

    def setter(pars, H0):
        pars.omch2, pars.H0 = omch2(H0), H0

    guess = float(np.clip(67., low, high))
    pars = isitide.set_params(H0=guess, ombh2=ombh2, omch2=omch2(guess), **params)
    try:
        pars.set_H0_for_theta(thetastar / 100., theta_H0_range=(low, high), est_H0=guess, setter_H0=setter)
    except isitide.baseconfig.CAMBParamRangeError as error:
        raise ValueError(f'{NO_H0} = {thetastar:.6f} in the H0 window [{window[0]:g}, {window[1]:g}], omch2 today in H0 [{low:g}, {high:g}]') from error
    return float(pars.H0)
