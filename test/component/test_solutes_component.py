"""
The solutes: MechaSolutes on a root of three sections, on MechaHydraulics' flows with
MECHA's osmotic presets: the Scharfetter–Gummel weights, the sinks, every node's balance and the mass, starch in the
cells only, the sucrose's osmotic potential on the presets' baseline.
"""
import numpy as np
import pytest

from openalea.mecha.component import MechaHydraulics
from openalea.mecha.geometry import INTERCELLULAR_TYPES, MEMBRANE
from openalea.mecha.osmotic import MechaOsmoticPresets
from openalea.mecha.solutes import GAS_CONSTANT, MechaSolutes, edge_weights, unreached_nodes

from plants import anatomy_data_structure, root

SOIL, DT = -1000., 3600.                               # hPa, s
SOURCE = 1e-12                                         # mol d-1 per cortex cell
STARCH = (2.0, 1.0)                                    # d-1


@pytest.fixture(scope="module")
def stepped():
    g, data_structure, anatomy = anatomy_data_structure(root(3, length=5e-3))
    owner = data_structure.owner("SubOrgan")
    data_structure.register("barrier", np.array([1., 3., 1.])[owner], location="node")
    data_structure.register("soil_psi", np.full(data_structure.n_nodes(), SOIL), location="node")
    presets = MechaOsmoticPresets(data_structure=data_structure)
    presets()
    baseline = np.asarray(data_structure.get("osmotic_potential")).copy()
    mecha = MechaHydraulics(data_structure=data_structure)
    mecha()
    solutes = MechaSolutes(data_structure=data_structure, time_step=DT)
    solutes.k_starch_synthesis, solutes.k_starch_degradation = STARCH
    air_space = np.isin(np.asarray(data_structure.get("tissue"), dtype=object), INTERCELLULAR_TYPES)   # no solute
    cortex = (np.asarray(data_structure.get("compartment_type")) == 0) & (np.asarray(data_structure.get("cgroup")) == 4) \
        & ~air_space
    data_structure.set("sucrose_source", np.where(cortex, SOURCE, 0.))
    previous = np.asarray(data_structure.get("sucrose")).copy(), np.asarray(data_structure.get("starch")).copy()
    solutes()
    return dict(data_structure=data_structure, presets=presets, solutes=solutes, baseline=baseline, previous=previous, cortex=cortex)


def test_edge_weights():
    """Pure diffusion: a = b = D_e; pure advection: upwind; the flow a − b = F at uniform c whatever P."""
    a, b = edge_weights([2., 0., 0., 1., 1.], [0., 3., -3., 50., -800.])
    np.testing.assert_array_equal(a[:3], [2., 3., 0.])
    np.testing.assert_array_equal(b[:3], [2., 0., 3.])
    np.testing.assert_allclose(a[3:] - b[3:], [50., -800.], rtol=1e-12)
    assert (a >= 0).all() and (b >= 0).all()


def test_liquid_edges_only(stepped):
    """No weight on the air edges; on the membranes, the flow carried is (1 − σ) Q."""
    data_structure = stepped["data_structure"]
    view = data_structure.to_graph_view()
    liquid = np.asarray(data_structure.get("liquid_node")) > 0
    a, b = np.asarray(data_structure.get("tail_weight")), np.asarray(data_structure.get("head_weight"))
    off = ~(liquid[view.tail] & liquid[view.head])
    assert ((a[off] == 0) & (b[off] == 0)).all()
    membrane = np.asarray(data_structure.get("network_path")) == MEMBRANE
    sigma, Q = np.asarray(data_structure.get("reflection_coefficient")), np.asarray(data_structure.get("flow"))
    np.testing.assert_allclose((a - b)[membrane], ((1. - sigma) * Q)[membrane],
                               atol=1e-12 * np.abs(Q).max())


def test_sinks_are_the_phloem_and_the_xylem(stepped):
    """The root has no Strasburger cells: its phloem (cgroup 11) and xylem (13) cells hold c_sink."""
    data_structure = stepped["data_structure"]
    sink = np.asarray(data_structure.get("sucrose_sink")) > 0
    compartment_type, cgroup = np.asarray(data_structure.get("compartment_type")), np.asarray(data_structure.get("cgroup"))
    liquid = np.asarray(data_structure.get("liquid_node")) > 0
    np.testing.assert_array_equal(sink, (compartment_type == 0) & np.isin(cgroup, (11, 13)) & liquid)
    assert sink.any()
    np.testing.assert_array_equal(np.asarray(data_structure.get("sucrose"))[sink], 0.)


def test_balances_and_mass(stepped):
    """Every free node's balance V Δ(c + s) / dt + B q = source; the mass gained is the sources' less what the sinks
    took; the sources reach the sinks (positive concentrations in between)."""
    data_structure = stepped["data_structure"]
    B = data_structure.to_graph_view().incidence
    c, s = np.asarray(data_structure.get("sucrose")), np.asarray(data_structure.get("starch"))
    c0, s0 = stepped["previous"]
    V, source = np.asarray(data_structure.get("node_volume")), np.asarray(data_structure.get("sucrose_source"))
    q = (np.asarray(data_structure.get("tail_weight")) * np.asarray(B.maximum(0).T @ c).ravel()
         - np.asarray(data_structure.get("head_weight")) * np.asarray((-B).maximum(0).T @ c).ravel())
    out = np.asarray(B @ q).ravel()
    dt = DT / 86400.
    free = (np.asarray(data_structure.get("liquid_node")) > 0) & (np.asarray(data_structure.get("sucrose_sink")) == 0)
    gained = V * ((c - c0) + (s - s0)) / dt
    np.testing.assert_allclose((gained + out - source)[free], 0., atol=1e-9 * SOURCE)
    sunk = -out[~free & (np.asarray(data_structure.get("liquid_node")) > 0)].sum()
    assert sunk > 0
    assert gained[free].sum() == pytest.approx(source.sum() - sunk, rel=1e-8)
    assert (c[stepped["cortex"]] > 0).all()


def test_starch_in_the_cells_only(stepped):
    data_structure = stepped["data_structure"]
    s, compartment_type = np.asarray(data_structure.get("starch")), np.asarray(data_structure.get("compartment_type"))
    assert (s[compartment_type != 0] == 0).all() and (s[stepped["cortex"]] > 0).all()


def test_osmotic_potential_on_the_presets_baseline(stepped):
    """The presets' π is their baseline plus the sucrose's −R T c on the cells; the walls keep the baseline."""
    data_structure = stepped["data_structure"]
    c, compartment_type = np.asarray(data_structure.get("sucrose")), np.asarray(data_structure.get("compartment_type"))
    cells = (compartment_type == 0) & (np.asarray(data_structure.get("liquid_node")) > 0)
    expected = np.where(cells, -GAS_CONSTANT * stepped["solutes"].solute_temperature * c, 0.)
    np.testing.assert_allclose(data_structure.get("sucrose_osmotic_potential"), expected, rtol=1e-12, atol=0)
    stepped["presets"]()
    np.testing.assert_allclose(data_structure.get("osmotic_potential"), stepped["baseline"] + expected, rtol=1e-12, atol=0)
    assert (np.asarray(data_structure.get("osmotic_potential"))[cells] < stepped["baseline"][cells]).any()


@pytest.mark.parametrize("rule", [1., 2.])
def test_no_sucrose_in_the_roots_air_spaces(rule):
    """The roots' air spaces (intercellular cells off the vapour path) hold no solute (root_air_space_solutes 1): not
    the solutes' nodes, no weight on their edges, no sucrose ever, over three steps on a root at barriers 0 (their
    membranes conducting) and 1; the mass gained is the sources' less what the sinks took, the water entering them
    leaving its solutes behind. 2 (the legacy's): liquid nodes as the cells, sucrose reaching them."""
    g, data_structure, anatomy = anatomy_data_structure(root(2, length=5e-3))
    owner = data_structure.owner("SubOrgan")
    data_structure.register("barrier", np.array([0., 1.])[owner], location="node")
    data_structure.register("soil_psi", np.full(data_structure.n_nodes(), SOIL), location="node")
    MechaOsmoticPresets(data_structure=data_structure)()
    MechaHydraulics(data_structure=data_structure)()
    solutes = MechaSolutes(data_structure=data_structure, time_step=DT)
    solutes.root_air_space_solutes = rule
    compartment_type = np.asarray(data_structure.get("compartment_type"))
    tissue = np.asarray(data_structure.get("tissue"), dtype=object)
    air = (compartment_type == 0) & np.isin(tissue, INTERCELLULAR_TYPES)
    cortex = (compartment_type == 0) & (np.asarray(data_structure.get("cgroup")) == 4) & ~air
    assert air.sum() > 0 and (air & (owner == 0)).sum() > 0
    data_structure.set("sucrose_source", np.where(cortex, SOURCE, 0.))
    view = data_structure.to_graph_view()
    B = view.incidence
    V = np.asarray(data_structure.get("node_volume"))
    dt = DT / 86400.
    for _ in range(3):
        c0, s0 = np.asarray(data_structure.get("sucrose")).copy(), np.asarray(data_structure.get("starch")).copy()
        solutes()
        c, s = np.asarray(data_structure.get("sucrose")), np.asarray(data_structure.get("starch"))
        liquid = np.asarray(data_structure.get("liquid_node")) > 0
        if rule == 2.:
            continue
        assert not liquid[air].any() and (c[air] == 0).all() and (s[air] == 0).all()
        a, b = np.asarray(data_structure.get("tail_weight")), np.asarray(data_structure.get("head_weight"))
        on_air = air[view.tail] | air[view.head]
        assert ((a[on_air] == 0) & (b[on_air] == 0)).all()
        q = a * np.asarray(B.maximum(0).T @ c).ravel() - b * np.asarray((-B).maximum(0).T @ c).ravel()
        out = np.asarray(B @ q).ravel()
        free = liquid & (np.asarray(data_structure.get("sucrose_sink")) == 0)
        gained = V * ((c - c0) + (s - s0)) / dt
        sunk = -out[liquid & ~free].sum()
        assert gained[free].sum() == pytest.approx(SOURCE * cortex.sum() - sunk, rel=1e-8)
    if rule == 2.:
        assert liquid[air].all() and (c[air] > 0).any()


def test_unreached_nodes_and_traps():
    """The steady state's reach (the reactions' _pin_unreached): a chain 0 – 1 – 3, the source at 0, 3 held; node 2
    hangs on 1 by a coupling of 1e-20 of the others (round-off): unreached, held at 0. Without the held node, the
    sucrose reaches 0, 1 and 3 and cannot leave them: traps; a first-order loss on 1 drains them again. A node held at
    a concentration ≠ 0 is a source."""
    incidence = np.array([[1., 0., 0.], [-1., 1., 1.], [0., 0., -1.], [0., -1., 0.]])   # edges 0→1, 1→3, 1→2
    weights = np.array([1., 1., 1e-20])
    source = np.array([1., 0., 0., 0.])
    unreached, trap = unreached_nodes(incidence, weights, weights, np.zeros(4), source,
                                      np.array([False, False, False, True]), np.zeros(4))
    assert unreached.tolist() == [False, False, True, False] and not trap.any()
    unreached, trap = unreached_nodes(incidence, weights, weights, np.zeros(4), source, np.zeros(4, dtype=bool),
                                      np.zeros(4))
    assert trap.tolist() == [True, True, False, True] and unreached.tolist() == [False, False, True, False]
    _, trap = unreached_nodes(incidence, weights, weights, np.array([0., 1., 0., 0.]), source, np.zeros(4, dtype=bool),
                              np.zeros(4))
    assert not trap.any()
    held = np.array([False, False, False, True])                     # a held node at 1 is a source too
    unreached, _ = unreached_nodes(incidence, weights, weights, np.zeros(4), np.zeros(4), held, np.array([0., 0., 0., 1.]))
    assert unreached.tolist() == [False, False, True, False]
