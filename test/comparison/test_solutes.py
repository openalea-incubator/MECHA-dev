"""
The solutes: MechaSolutes against the reactions branch's transport (its needle,
``simulations/needle.py``) on GRANAP's ``NeedleAnatomy(seed=42)``, both fed the reactions' water flows (its needle's
water state, scenario 1) and its membranes' σ (the water's, which its solutes carry since 0978e5f; its air spaces out
of the transport since 97b7140: its problems r1, r2, r3 and r12 fixed upstream): the diffusion (every edge's), the
volumes, the sinks, one implicit Euler step from a mesophyll pulse; with a photosynthetic source (the reactions'
increment before the step, the port's equivalent source C V Δc / dt); with starch, against the reactions' operator in
the coupled system with the reaction in the cells only (Q-U4: the reactions' runs it in the walls too, r4).
"""
import numpy as np
import pytest

from legacy_run import legacy_reactions_step
from solute_case import D_APO, D_MEM, D_PD, DT, mesophyll_source, needle_case as _needle_case, port_step as _run

pytestmark = pytest.mark.slow    # minutes long: run before a release or a merge to main (pytest -m slow)

STARCH = (2.0, 1.0)                                           # d-1: synthesis, degradation (the diurnal runs')
PHOTOSYNTHESIS = 5e-6                                         # mol cm-3: the diurnal runs' c_photo, at g = 1


@pytest.fixture(scope="module")
def needle_case():
    return _needle_case()


def test_diffusion_and_volumes(needle_case):
    """Every edge's diffusion conductance against the reactions' D (the same pairs; to 1e-15: its membranes'
    D_mem × L × h order), the volumes exactly."""
    c, data_structure = needle_case, needle_case["data_structure"]
    De = sum(np.asarray(data_structure.get(f"{compartment_type}_diffusion_factor")) * d for compartment_type, d in
             (("apoplastic", D_APO), ("symplastic", D_PD), ("membrane", D_MEM)))[c["edges"]]
    D = c["reference"]["D"].tocsr()
    legacy = np.asarray(D[c["ends"][:, 0], c["ends"][:, 1]]).ravel()
    np.testing.assert_allclose(De, legacy, rtol=1e-15, atol=0)
    off = D.copy()
    off.setdiag(0)
    off.eliminate_zeros()
    assert (De != 0).sum() == off.nnz // 2
    volume = np.asarray(data_structure.get("node_volume"))[c["nodes"]]
    np.testing.assert_array_equal(volume[c["liquid"]], c["reference"]["volumes"][c["index"]][c["liquid"]])


def test_sinks(needle_case):
    c = needle_case
    c["solutes"]()
    sink = np.asarray(c["data_structure"].get("sucrose_sink"))[c["nodes"]] > 0
    legacy = np.isin(c["index"], list(c["reference"]["bc"]))
    assert sink.sum() > 0 and np.array_equal(sink, legacy & c["liquid"])


def test_one_step(needle_case):
    """From the mesophyll pulse, the membranes carrying (1 − σ) Q: every liquid node's sucrose to 1e-11 of the range,
    the mass to 1e-12."""
    c = needle_case
    sucrose, _ = _run(c, c["reference"])
    reference = c["reference"]["c1"][c["index"]]
    liquid = c["liquid"]
    np.testing.assert_allclose(sucrose[liquid], reference[liquid], rtol=0, atol=1e-11 * abs(reference).max())
    volume = c["reference"]["volumes"][c["index"]]
    assert (volume * sucrose)[liquid].sum() == pytest.approx((volume * reference)[liquid].sum(), rel=1e-12)


def test_one_step_with_photosynthesis(needle_case):
    """The reactions' increment c_photo in the mesophyll before the step is the source V c_photo / dt."""
    c = needle_case
    meso = c["reference"]["kinds"]["meso"]
    reference = legacy_reactions_step(c["organ"], d_apo=D_APO, d_pd=D_PD, d_mem=D_MEM, dt=DT,
                                      source={i: PHOTOSYNTHESIS for i in meso})
    source = mesophyll_source(c, reference, PHOTOSYNTHESIS)
    sucrose, _ = _run(c, reference, source=source)
    expected = reference["c1"][c["index"]]
    liquid = c["liquid"]
    np.testing.assert_allclose(sucrose[liquid], expected[liquid], rtol=0, atol=1e-11 * abs(expected).max())


def test_one_step_with_starch(needle_case):
    """
    Sucrose and starch coupled by the reaction, against the reactions' MultiSoluteTransport with the reaction in the
    liquid cells only (Q-U4): to 1e-11 of the ranges; the walls hold no starch. Its own reaction in the walls too (r4)
    is a reviewed difference, measured.
    """
    c = needle_case
    reference = legacy_reactions_step(c["organ"], d_apo=D_APO, d_pd=D_PD, d_mem=D_MEM, dt=DT, starch=STARCH,
                                      cells_only=True)
    sucrose, starch = _run(c, reference, starch=STARCH)
    liquid = c["liquid"]
    for port, legacy in ((sucrose, reference["c1"]), (starch, reference["starch1"])):
        legacy = legacy[c["index"]]
        np.testing.assert_allclose(port[liquid], legacy[liquid], rtol=0, atol=1e-11 * abs(legacy).max())
    walls = liquid & (c["index"] < reference["network"].n_wall_junction)
    assert (starch[walls] == 0).all() and (starch[liquid & ~walls] > 0).any()
    everywhere = legacy_reactions_step(c["organ"], d_apo=D_APO, d_pd=D_PD, d_mem=D_MEM, dt=DT, starch=STARCH)
    volume = reference["volumes"]
    r4 = abs(volume * (everywhere["starch1"] - reference["starch1"])).sum() / (volume * reference["starch1"]).sum()
    print(f"r4: the walls' reaction changes the starch mass by {r4:.3e} (relative)")
    assert r4 > 0.                                   # 0.61 at this step (plan §28a)


def test_one_step_with_storage_and_decay(needle_case):
    """The capacitance's storage fractions (C_wall 0.3, C_cell 0.8) and a first-order degradation (k_deg 0.5 d⁻¹) of
    the reactions' SoluteTransport: the port's storage_fraction_wall, _cell and k_decay, to 1e-11 of the range."""
    c = needle_case
    reference = legacy_reactions_step(c["organ"], d_apo=D_APO, d_pd=D_PD, d_mem=D_MEM, dt=DT, storage=(0.3, 0.8),
                                      k_deg=0.5)
    sucrose, _ = _run(c, reference, storage=(0.3, 0.8), k_decay=0.5)
    expected = reference["c1"][c["index"]]
    liquid = c["liquid"]
    np.testing.assert_allclose(sucrose[liquid], expected[liquid], rtol=0, atol=1e-11 * abs(expected).max())
    plain, _ = _run(c, c["reference"])
    assert np.abs(plain - sucrose)[liquid].max() > 1e-3 * abs(expected).max()      # the options matter


def test_crank_nicolson(needle_case):
    """θ = 0.5 (Crank–Nicolson, solute_theta): sucrose and starch coupled by the reaction against the reactions'
    MultiSoluteTransport (its reaction in the cells only, Q-U4; it takes no k_deg), and sucrose alone with storage
    fractions and a first-order loss against its SoluteTransport: to 1e-11 of the ranges."""
    c = needle_case
    liquid = c["liquid"]
    c["solutes"].solute_theta = 0.5
    try:
        reference = legacy_reactions_step(c["organ"], d_apo=D_APO, d_pd=D_PD, d_mem=D_MEM, dt=DT, starch=STARCH,
                                          cells_only=True, theta=0.5)
        sucrose, starch = _run(c, reference, starch=STARCH)
        for port, legacy in ((sucrose, reference["c1"]), (starch, reference["starch1"])):
            legacy = legacy[c["index"]]
            np.testing.assert_allclose(port[liquid], legacy[liquid], rtol=0, atol=1e-11 * abs(legacy).max())
        reference = legacy_reactions_step(c["organ"], d_apo=D_APO, d_pd=D_PD, d_mem=D_MEM, dt=DT, storage=(0.3, 0.8),
                                          k_deg=0.5, theta=0.5)
        sucrose, _ = _run(c, reference, storage=(0.3, 0.8), k_decay=0.5)
        expected = reference["c1"][c["index"]]
        np.testing.assert_allclose(sucrose[liquid], expected[liquid], rtol=0, atol=1e-11 * abs(expected).max())
    finally:
        c["solutes"].solute_theta = 1.


def _steady(case, d_apo, d_mem):
    """The steady state on the reactions' flows, a source of 1e-12 mol d⁻¹ in each mesophyll cell: the legacy's
    SoluteTransport.solve without a time step, and the port's solute_solve 3 (the legacy's concentrations, or the
    error each raises)."""
    from openalea.mecha.legacy_reactions.utils.solute_transport import SoluteGeometry, SoluteTransport
    reference = case["reference"]
    mecha = reference["reference"]["mecha"]
    transport = SoluteTransport(mecha, {"apo_wall": d_apo, "plasmodesmata": D_PD, "membrane": d_mem}, None,
                                mode="full", geometry=SoluteGeometry(mecha))
    rhs = np.zeros(transport._matrix_size)
    rhs[reference["kinds"]["meso"]] = -1e-12
    by_legacy = dict(zip(case["index"].tolist(), case["nodes"].tolist()))
    source = np.zeros(case["data_structure"].n_nodes())
    source[[by_legacy[i] for i in reference["kinds"]["meso"]]] = 1e-12
    solutes = case["solutes"]
    solutes.solute_solve, solutes.d_apoplast, solutes.d_membrane = 3., d_apo, d_mem
    try:
        outcome = []
        for solve in (lambda: transport.solve(0, 0, 1, rhs, boundary_conditions=reference["bc"], scheme="sg"),
                      lambda: _run(case, reference, source=source)[0]):
            try:
                outcome.append(solve())
            except RuntimeError as error:
                outcome.append(error)
        return outcome
    finally:
        solutes.solute_solve, solutes.d_apoplast, solutes.d_membrane = 1., D_APO, D_MEM


def test_steady_state(needle_case):
    """The steady state on the reactions' flows (develop's and the reactions' solve without a time step; the port's
    solute_solve 3): every liquid node's sucrose to 1e-11 of the range."""
    c = needle_case
    legacy, port = _steady(c, D_APO, D_MEM)
    legacy = legacy[c["index"]]
    liquid = c["liquid"]
    np.testing.assert_allclose(port[liquid], legacy[liquid], rtol=0, atol=1e-11 * abs(legacy[liquid]).max())


def test_no_steady_state(needle_case):
    """Walls and membranes at 1e-20 cm² d⁻¹ (the reactions' misco_steady.py): the sucrose the water carries to the
    evaporating walls cannot leave them, no steady state; both raise, on the same 4741 nodes (dcd2da6's
    _pin_unreached, the port's unreached_nodes)."""
    legacy, port = _steady(needle_case, 1e-20, 1e-20)
    assert isinstance(legacy, RuntimeError) and isinstance(port, RuntimeError)
    assert "4741 node(s)" in str(legacy) and "4741 node(s)" in str(port)


def test_steady_state_diagnostics(needle_case):
    """The steady state's diagnostics against the reactions' needle.py _steady_metrics (dcd2da6), computed from its
    transport on the same steady state: the mean mesophyll sucrose, the sinks' uptake (its transport into them), the
    stored sucrose (its free nodes'), the turnover, the loading resistance, the plasmodesmata's share of the uptake,
    the flux-weighted Péclet number (its (1 − σ) F / D_e): to 1e-9."""
    from openalea.mecha.legacy_reactions.utils.solute_transport import SoluteGeometry, SoluteTransport
    c = needle_case
    reference = c["reference"]
    mecha = reference["reference"]["mecha"]
    transport = SoluteTransport(mecha, {"apo_wall": D_APO, "plasmodesmata": D_PD, "membrane": D_MEM}, None,
                                mode="full", geometry=SoluteGeometry(mecha))
    rhs = np.zeros(transport._matrix_size)
    meso = reference["kinds"]["meso"]
    rhs[meso] = -1e-12
    bc = reference["bc"]
    legacy = transport.solve(0, 0, 1, rhs, boundary_conditions=bc, scheme="sg")
    T = transport.spatial_operator(h=0, i_maturity=0, i_scenario=1, operators="T", scheme="sg").tocsr()
    volume = reference["volumes"]
    sinks = np.array(sorted(set(reference["kinds"].get("strasburger") or reference["kinds"]["phloem"])
                            | set(reference["kinds"]["xylem"])))
    q = float((T @ legacy)[sinks].sum())
    c_meso = float((volume[meso] * legacy[meso]).sum() / volume[meso].sum())
    interior = np.ones(legacy.size, dtype=bool)
    interior[list(bc)] = False
    mass = float((volume * legacy)[interior].sum())
    graph = reference["network"].graph
    ij = np.array([(mecha.indice[u], mecha.indice[v]) for u, v in graph.edges()])
    paths = np.array([a.get("path") for _, _, a in graph.edges(data=True)])
    i, j = ij[:, 0], ij[:, 1]
    J = np.asarray(T[j, i]).ravel() * legacy[i] - np.asarray(T[i, j]).ravel() * legacy[j]
    A = transport.build_advection_matrix(0, 1).tocsr()
    D = transport.build_diffusion_matrix(0, 0).tocsr()
    d_e = np.asarray(D[i, j]).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        pe = np.where(d_e > 0, (np.asarray(A[j, i]).ravel() - np.asarray(A[i, j]).ravel()) / d_e, np.nan)
    sink = np.zeros(legacy.size, dtype=bool)
    sink[sinks] = True
    uptake = np.where(~sink[i] & sink[j], J, 0.) - np.where(sink[i] & ~sink[j], J, 0.)
    load_fraction = uptake[paths == "plasmodesmata"].sum() / uptake.sum()
    ok = np.isfinite(pe) & (J != 0)
    mean_pe = (np.abs(J[ok]) * np.abs(pe[ok]) * np.sign(J[ok] * pe[ok])).sum() / np.abs(J[ok]).sum()
    expected = {"mesophyll_sucrose": c_meso, "sink_uptake": q, "stored_sucrose": mass, "sucrose_turnover": mass / q,
                "loading_resistance": c_meso / q, "plasmodesmata_loading_fraction": load_fraction,
                "mean_peclet": mean_pe}
    by_legacy = dict(zip(c["index"].tolist(), c["nodes"].tolist()))
    source = np.zeros(c["data_structure"].n_nodes())
    source[[by_legacy[k] for k in meso]] = 1e-12
    solutes = c["solutes"]
    solutes.solute_solve = 3.
    try:
        _run(c, reference, source=source)
    finally:
        solutes.solute_solve = 1.
    section = int(np.flatnonzero(c["data_structure"].entity_ids("SubOrgan") == c["data_structure"].entity_ids("SubOrgan")[0])[0])
    for name, value in expected.items():
        port = float(np.asarray(c["data_structure"].get(name))[section])
        assert port == pytest.approx(value, rel=1e-9), name
