"""
The plant problem's water and sucrose at their coupled steady state (the reactions branch's misco_steady.py):
MechaWaterAndSolutes, MechaHydraulics and MechaSolutes composed, their declarations kept (the hydraulics' states
the solutes' inputs), one graph system of its own. Its schedule (the solutes' solves on given flows removed, their
_tail_weight after the hydraulics' rates, the coupled solve after the water's), its bases' unchanged; on GRANAP's
needle (simulate_needle(coupled=True)): the sinks take what the mesophyll makes, the state is the fixed point of
the two components (the water on its sucrose's osmotic potentials, the sucrose's steady state on those flows,
recomputed from zero), its flows split by their drivers close, the sucrose's pull among them; another solve refused.
"""
from dataclasses import fields

import numpy as np
import pytest

from openalea.metafspm import Planting, Scene, planting
from openalea.metafspm.coupling.choregrapher import Choregrapher

from openalea.mecha import simulation
from openalea.mecha.component import MechaHydraulics
from openalea.mecha.postprocess import flow_decomposition
from openalea.mecha.solutes import MechaSolutes
from openalea.mecha.water_and_solutes import MechaWaterAndSolutes


def _stages(cls):
    return {f.name: Choregrapher().stages_of(priority) for priority, group in Choregrapher().schedule_of(cls).items()
            for f in group}


def _order(cls):
    return [f.name for group in Choregrapher().schedule_of(cls).values() for f in group]


def test_the_schedule_of_the_composed_component():
    stages, order = _stages(MechaWaterAndSolutes), _order(MechaWaterAndSolutes)
    assert not {"transport", "steady_transport", "steady_coupled", "unreached_node"} & set(stages)
    assert stages["tail_weight"] == ("rate", "actual") and stages["conductance"] == ("rate",)
    assert order.index("tail_weight") > max(order.index(name) for name, stage in stages.items() if stage == ("rate",))
    assert order.index("plant_problem") < order.index("coupled_reach") < order.index("water_and_sucrose")
    assert _stages(MechaSolutes)["tail_weight"] == ("rate",) and "steady_transport" in _stages(MechaSolutes)
    assert MechaSolutes._tail_weight.__qualname__ == "MechaSolutes._tail_weight"
    roles = {f.name: f.metadata.get("role") for f in fields(MechaWaterAndSolutes)}
    assert roles["flow"] == roles["node_volume"] == roles["sucrose"] == "state_variable"     # the first base's


@pytest.fixture(scope="module")
def needle():
    return simulation.simulate_needle(coupled=True)


def test_the_sinks_take_what_the_mesophyll_makes(needle):
    summary = needle.summary
    assert summary["sink_uptake"] == pytest.approx(summary["sucrose_production"], rel=1e-9)
    assert np.asarray(needle.data_structure.get("unreached_node")).sum() == 0


def test_the_coupled_state_is_the_two_components_fixed_point(needle):
    """The water re-solved on the coupled sucrose's osmotic potentials, then the sucrose's steady state on those flows
    from zero (MechaHydraulics, MechaSolutes, solute_solve 3), give the coupled state back."""
    coupled = needle.data_structure
    scenario = dict(simulation.NEEDLE, collar_psi=-200., transpiration_rate=1.7, assimilation=3.6, solute_solve=3.,
                    leaf_elements=1, leaf_element_length=2e-3)
    check = Scene(planting([Planting()], simulation._NeedleInTheLight, scenario))
    data = check.populations[0].data_structure
    data.set("sucrose_osmotic_potential", np.asarray(coupled.get("sucrose_osmotic_potential")))
    check.run()
    for name, tolerance in (("psi", 1e-11), ("flow", 1e-9), ("sucrose", 1e-9)):
        expected = np.asarray(coupled.get(name), dtype=float)
        np.testing.assert_allclose(np.asarray(data.get(name), dtype=float), expected, rtol=0,
                                   atol=tolerance * np.abs(expected).max(), err_msg=name)


def test_the_coupled_flows_split_by_their_drivers(needle):
    model = needle.model
    flows = np.asarray(needle.data_structure.get("flow"), dtype=float).copy()
    parts = flow_decomposition(model.presets, model.water_and_solutes, model.water_and_solutes)
    assert parts["closure"] < 1e-9
    np.testing.assert_array_equal(np.asarray(needle.data_structure.get("flow")), flows)    # put back
    drivers = needle.drivers()
    assert drivers.loc["sucrose's osmotic pull", "membrane water share"] > 1e-3
    uncoupled = simulation.simulate_needle().summary
    assert needle.summary["mesophyll_sucrose"] < uncoupled["mesophyll_sucrose"]     # its pull acts on the water


def test_another_solve_is_refused():
    scenario = dict(simulation.NEEDLE, collar_psi=-200., transpiration_rate=1.7, assimilation=3.6, solute_solve=3.,
                    leaf_elements=1, leaf_element_length=2e-3)
    scene = Scene(planting([Planting()], simulation._CoupledNeedleInTheLight, scenario))
    with pytest.raises(ValueError, match="coupled steady state of the plant problem only"):
        scene.run()


def test_the_bases_keep_their_own_steps():
    assert "water_and_sucrose" not in _order(MechaHydraulics) and "coupled_reach" not in _order(MechaSolutes)
