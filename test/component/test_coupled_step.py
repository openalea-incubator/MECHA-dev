"""
The water and the sucrose coupled within a time step (the reactions branch's coupled_implicit_step, dd01f17): no
solver of MECHA's, a coupling between its components, metafspm's FixedPoint over the osmotic presets, the hydraulics
and the solutes, each run again from its state at the step's start (the solutes from c_prev) until what they write
no longer changes. On GRANAP's needle of two elements, its transpiration and assimilation per green area: the
iteration converges at a tolerance above the water's round-off (relative 1e-8; absolute 1e-15 for the variables
whose value is round-off, a phloem junction's flows), the water re-solved on the converged sucrose does not move,
and the result differs from the lagged step's (the water on the step's start sucrose). Its flows split by their
drivers (postprocess.flow_decomposition, the reactions' dcd2da6): the transpiration's, the sucrose's osmotic
potentials', the rest.
"""
import warnings

import numpy as np
import pytest

from openalea.metafspm import CompositeModel, Planting, planting, Scene
from openalea.metafspm.coupling.iteration import FixedPoint

from openalea.granap.metafspm.architectures import Needle
from openalea.granap.metafspm.component import GranapAnatomy, junction_rules
from openalea.mecha.component import MechaHydraulics
from openalea.mecha.osmotic import MechaOsmoticPresets
from openalea.mecha.postprocess import flow_decomposition
from openalea.mecha.solutes import MechaSolutes
from openalea.mecha.stand_ins import Photosynthesis, Transpiration

SCENARIO = {"leaf_elements": 2, "leaf_element_length": 2e-3, "leaf_anatomy": {"preset": "for_needle", "seed": 42},
            "kw": 2.5634e-3, "kw_meso_hypo": 1e-16, "kmb": 3.6314e-4, "presets_sections": 2., "s_factor": 0.7,
            "collar_condition": 1., "collar_psi": -5000., "standard_solve": 0.,
            "transpiration_rate": 1.7, "assimilation": 20.}
STEPS = tuple(f"NeedleWaterAndSugars.{name}" for name in ("osmotic", "hydraulics", "solutes"))


class NeedleWaterAndSugars(CompositeModel):
    initiators = (Needle, GranapAnatomy)
    from_scale, nodes, wiring = "SubOrgan", "Compartment", junction_rules
    parts = {"anatomy": GranapAnatomy, "transpiration": Transpiration, "osmotic": MechaOsmoticPresets,
             "hydraulics": MechaHydraulics, "photosynthesis": Photosynthesis, "solutes": MechaSolutes}


def _step(coupling):
    scene = Scene(planting([Planting()], NeedleWaterAndSugars, SCENARIO), coupling=coupling)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)       # FixedPoint's "not converged" fails the test
        scene.run()
    return scene, scene.populations[0].data_structure


@pytest.fixture(scope="module")
def steps():
    return _step("explicit"), _step(FixedPoint(steps=STEPS, relative_tolerance=1e-8, absolute_tolerance=1e-15))


def test_the_iteration_converges(steps):
    (_, _), (scene, _) = steps
    count = scene.coupling_iterations
    assert count["not_converged"] == 0 and 2 < count["most"] < 20


def test_the_water_on_the_converged_sucrose_does_not_move(steps):
    (_, _), (scene, data_structure) = steps
    psi = np.asarray(data_structure.get("psi")).copy()
    model = scene.populations[0].instance
    model.osmotic()
    model.hydraulics()
    assert abs(np.asarray(data_structure.get("psi")) - psi).max() <= 1e-8 * abs(psi).max()


def test_the_coupling_within_the_step_differs_from_the_lagged_one(steps):
    (_, lagged), (_, fixed) = steps
    c, reference = np.asarray(lagged.get("sucrose")), np.asarray(fixed.get("sucrose"))
    assert 1e-4 < abs(c - reference).max() / abs(reference).max() < 0.1


def test_no_boundary_exchange_where_the_flows_balance(steps):
    """The liquid boundary is the water problem's (boundary_node): elsewhere the solutes exchange exactly nothing."""
    (_, data_structure), _ = steps
    interior = np.asarray(data_structure.get("boundary_node")) == 0
    assert interior.sum() > 0
    assert (np.asarray(data_structure.get("boundary_outflow"))[interior] == 0).all()
    assert (np.asarray(data_structure.get("boundary_source"))[interior] == 0).all()


def test_the_flows_split_by_their_drivers(steps):
    """The parts add up to the flows (the water problem is affine); all the transpiration leaves through the stomata
    in the transpiration's part, none in the others (no transpiration there); the step's variables are kept."""
    (_, _), (scene, data_structure) = steps
    model = scene.populations[0].instance
    flow = np.asarray(data_structure.get("flow")).copy()
    parts = flow_decomposition(model.osmotic, model.hydraulics, model.solutes)
    assert parts["closure"] < 1e-8
    stomatal = np.asarray(data_structure.get("network_path")) == 6
    transpired = np.asarray(data_structure.get("leaf_transpiration")).sum()
    assert parts["transpiration"][stomatal].sum() == pytest.approx(transpired, rel=1e-8)
    for name in ("base", "osmotic"):
        assert abs(parts[name][stomatal].sum()) <= 1e-8 * transpired
    assert np.isfinite(parts["mean_peclet_transpiration"]).all() and np.isfinite(parts["mean_peclet_osmotic"]).all()
    assert np.array_equal(np.asarray(data_structure.get("flow")), flow)
