"""
flux_budget.py
==============
Constant-flux needle scenario (Neumann BCs, no diurnal variation).

    Ψ_xyl = −200 hPa                    (Dirichlet, sets the potential level)
    E     = const  mmol m⁻² s⁻¹         outward through the air spaces
    A     = const  µmol m⁻² s⁻¹         → sucrose, evenly over the mesophyll

Starting from a sucrose-free needle, the march runs until sucrose export into
the phloem loading zone (Strasburger + sieve cells) balances production on
average over ``balance_window``.  The xylem is NOT a sink (σ_xylem = 1).
Output: export / production over time (instantaneous and cumulative).
"""

import glob
import os
import numpy as np
from dataclasses import replace
from itertools import product

from needle import (_OUT_DIR, DIFF_SUCROSE, Anatomy, Experiment, JFNK, NeumannBC,
                    NoCoupling, Picard, SimResult, Solute, TimeStepping, SteadyState, run_experiments)
from post_sim import (_STEADY_METRIC_LABELS, anatomy_plot, flow_decomposition, flow_decomposition_plot,
                      has_sink_distance, sink_distance_plot, sink_distance_profiles,
                      steady_metric_vs_ae_plot)

#COUPLINGS = {'none': NoCoupling(), 'picard': Picard(), 'jfnk': JFNK()}

D_PD_SUCROSE = 0.6 * DIFF_SUCROSE
_OUT_DIR = os.path.join(_OUT_DIR, 'steady_state', 'n6')


EXPERIMENT = Experiment(
    label='flux_budget_steady',
    anatomy=Anatomy(seed=42),
    solute=Solute(d_pd=D_PD_SUCROSE, d_apo=1e-20, d_mem=1e-20, sigma=1.0, sigma_xylem=1.0),
    bc=NeumannBC(
        psi_xyl=-200.0,
        transpiration_E=1.7,       # mmol m⁻² s⁻¹
        assimilation_A=3.6,        # µmol m⁻² s⁻¹
        ref_area=None,             # m²; None → outer perimeter × slice height
        sinks=('strasburger', 'phloem'),
    ),
    dynamics=SteadyState(),
    coupling=JFNK(max_iter=25),
)

# (E, A) in (mmol m⁻² s⁻¹, µmol m⁻² s⁻¹)
VALUES_n17 = ((0.3475854, 2.195323), (0.4061078, 5.528739), (0.4000667, 6.861486), (0.4019172, 9.696612), (0.3962713, 11.92927))
VALUES_s49 = ((1.71, 6.24), (1.66, 12.90), (1.62, 15.37), (1.57, 19.14), (1.51, 20.64))
VALUES_s38 = ((0.8965178, 4.055882), (0.8325153, 8.113755), (0.7711562,	9.495983), (0.7405828, 12.24407), (0.700708, 13.64662))
VALUES_n6 = ((0.21, 1.26), (0.20, 2.72), (0.18, 3.15), (0.17, 4.14), (0.16, 4.86))

VALUES_NIG = (*VALUES_n6, *VALUES_n17)
VALUES_SYL = (*VALUES_s38, *VALUES_s49)

VALUES_ALL = (*VALUES_NIG, *VALUES_SYL)

EXPS = [
    EXPERIMENT.replace(
        label=f'flux_budget_steady_E{E:.1f}_A{A:.1f}',
        bc=replace(EXPERIMENT.bc, transpiration_E=E, assimilation_A=A),
    )
    for E, A in VALUES_n6
]

if __name__ == '__main__':
    RUN_SIMULATION = False    # False: skip the run, re-plot from the stored .npz
    DECOMPOSE_FLOW = False    # split water flux / Péclet into transpiration and osmotic parts
    PLOT_ANATOMY = False
    PLOT_FLOWS = False        # per-link network plots (total + decomposed if available)
    PLOT_SINK_DISTANCE = True  # Ψ_total, π_os, sucrose vs. network distance to the closest sink
    SINK_TYPE = 'sucrose'         # closest sink counted: 'water' | 'sucrose' | 'both'
    SINK_DIST_LAYERS = dict(scatter=True, mean=True, std=True, histogram=True)
    FIG_FMT = 'pdf'
    COMPARE_DATASETS = False   # overlay stored n6/n17/s38/s49 results per metric


    if RUN_SIMULATION:
        results = run_experiments(EXPS, max_workers=None)
        for res in results:
            stem = os.path.join(_OUT_DIR, f"needle_{res.params['label']}")
            res.save(stem + '.npz')
    else:
        results = []
        stem = []
        for experiment in EXPS:        
            stem = os.path.join(_OUT_DIR, f"needle_{experiment.__getattribute__('label')}")

            if not os.path.exists(stem + '.npz'):
                raise FileNotFoundError(f"{stem}.npz not found; run with RUN_SIMULATION = True first.")
            res = SimResult.load(stem + '.npz')
            print(f"Loaded: {stem}.npz")
            results.append(res)
    
    for res in results:
        e = res.extras
        print(res.summary())
        stem = os.path.join(_OUT_DIR, f"needle_{res.params['label']}")

        if DECOMPOSE_FLOW and 'edge_evapo' not in e:
            flow_decomposition(res)
            res.save(stem + '.npz')
        if 'edge_evapo' in e:
            print(f"  Péclet split: transpiration {float(e['peclet_evapo']):+.4f}  "
                f"sucrose-osmotic {float(e['peclet_osmo']):+.4f}  "
                f"background {float(e['peclet_base']):+.4f}  "
                f"(total {float(e['mean_peclet']):+.4f}, closure {float(e['closure_residual']):.1e})")
            print(f"Saved: {flow_decomposition_plot(res, f'{stem}_peclet_split.{FIG_FMT}')}")

        if PLOT_ANATOMY:
            print(f"Saved: {anatomy_plot(res, f'{stem}_anatomy.{FIG_FMT}')}")
        if PLOT_FLOWS:
            quantities = [('solute', 'sucrose_flow'), ('water', 'water_flow'), ('peclet', 'peclet')]
            if 'edge_evapo' in e:
                quantities += [('water_evapo', 'water_flow_evapo'), ('water_osmo', 'water_flow_osmo'),
                            ('peclet_evapo', 'peclet_evapo'), ('peclet_osmo', 'peclet_osmo')]
            for quantity, tag in quantities:
                print(f"Saved: {res.plot_flow_network(f'{stem}_{tag}.{FIG_FMT}', quantity=quantity, tol_decades=2.0)}")
        if PLOT_SINK_DISTANCE:
            if not has_sink_distance(res, SINK_TYPE):
                sink_distance_profiles(res, sink_type=SINK_TYPE)
                res.save(stem + '.npz')
            print(f"Saved: {sink_distance_plot(res, f'{stem}_sink_distance_{SINK_TYPE}.{FIG_FMT}', quantities=('psi_total', 'pi_os', 'sucrose'), sink_type=SINK_TYPE, **SINK_DIST_LAYERS)}")

    for key in _STEADY_METRIC_LABELS:

        print(f"Saved: {steady_metric_vs_ae_plot(results, os.path.join(_OUT_DIR, f'{key}_vs_AE.{FIG_FMT}'), metric=key)}")

    if COMPARE_DATASETS:
        steady_dir = os.path.dirname(_OUT_DIR)
        cmp_dir = os.path.join(steady_dir, 'comparison')
        os.makedirs(cmp_dir, exist_ok=True)
        series = {}
        for name in ('n6', 'n17', 's38', 's49'):
            files = sorted(glob.glob(os.path.join(steady_dir, name, 'needle_*.npz')))
            if not files:
                print(f"  {name}: no stored results, skipped")
                continue
            series[name] = [SimResult.load(f) for f in files]
        for key in ('turnover', 'loading_resistance', 'mean_peclet', 'max_assimilation'):
            path = os.path.join(cmp_dir, f'{key}_vs_AE.{FIG_FMT}')
            print(f"Saved: {steady_metric_vs_ae_plot(series, path, metric=key)}")