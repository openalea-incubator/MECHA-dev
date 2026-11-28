"""
The gas-exchange stand-ins on GRANAP's needle: a transpiration given per green area (Transpiration's
transpiration_rate, mmol m⁻² s⁻¹), and the sucrose its mesophyll produces from a net assimilation (Photosynthesis,
µmol CO₂ m⁻² s⁻¹), both over the section's green area (the architecture's: Adel's elements'); the reactions
branch's Neumann needle (b038c20) in the port's terms: the transpiration leaves at the leaf surface.
"""
import numpy as np
import pytest

from openalea.mecha.component import MechaHydraulics
from openalea.mecha.stand_ins import Photosynthesis, Transpiration

from plants import anatomy_data_structure, needle, needle_anatomy_component, root

AREA = 2e-7                                            # m2, the section's green area
E, A = 1.7, 3.6                                        # mmol m-2 s-1, µmol m-2 s-1 (misco_steady.py's first pair)


@pytest.fixture(scope="module")
def section():
    g, data_structure, anatomy = anatomy_data_structure(needle(), needle_anatomy_component())
    data_structure.register("barrier", np.ones(data_structure.n_nodes()), location="node")
    data_structure.register("green_area", np.full(data_structure.entity_ids("SubOrgan").size, AREA), location="SubOrgan")
    return data_structure


def test_transpiration_per_green_area(section):
    """E × the organ's green area, as liquid water (18.015 cm³ mol⁻¹), leaves at its leaf surface."""
    Transpiration(data_structure=section, transpiration_rate=E)()
    expected = E * 1e-3 * 18.015 * 86400. * AREA
    leaf = np.asarray(section.get("leaf_transpiration"))
    assert leaf.max() == pytest.approx(expected, rel=1e-15) and np.count_nonzero(leaf) == 1
    mecha = MechaHydraulics(data_structure=section)
    mecha()
    surface = np.asarray(section.get("compartment_type")) == 3
    assert np.asarray(section.get("surface_inflow"))[surface].sum() == pytest.approx(-expected, rel=1e-12)


def test_sucrose_from_the_assimilation(section):
    """A × the green area as sucrose (12 C), × sucrose_carbon_fraction, on the mesophyll cells by volume; a
    gas-exchange model's An in place of the plant's assimilation."""
    MechaHydraulics(data_structure=section)()                      # the volumes
    photosynthesis = Photosynthesis(data_structure=section, assimilation=A, sucrose_carbon_fraction=0.5)
    photosynthesis()
    expected = A * AREA * 1e-6 * 86400. * 0.5 / 12
    assert np.asarray(section.get("sucrose_production")).sum() == pytest.approx(expected, rel=1e-15)
    source = np.asarray(section.get("sucrose_source"))
    mesophyll = np.asarray(section.get("tissue"), dtype=object) == "mesophyll"
    volume = np.asarray(section.get("node_volume"))
    assert source.sum() == pytest.approx(expected, rel=1e-12) and (source[~mesophyll] == 0).all()
    np.testing.assert_allclose(source[mesophyll] / volume[mesophyll], expected / volume[mesophyll].sum(), rtol=1e-12)
    section.register("An", np.full(section.entity_ids("SubOrgan").size, 2 * A), location="SubOrgan")
    photosynthesis()
    assert np.asarray(section.get("sucrose_source")).sum() == pytest.approx(2 * expected, rel=1e-12)


def test_assimilating_without_mesophyll_raises():
    g, data_structure, anatomy = anatomy_data_structure(root(1, length=5e-3))
    data_structure.register("barrier", np.ones(data_structure.n_nodes()), location="node")
    data_structure.register("green_area", np.full(data_structure.entity_ids("SubOrgan").size, AREA), location="SubOrgan")
    MechaHydraulics(data_structure=data_structure)()
    with pytest.raises(ValueError, match="without mesophyll"):
        Photosynthesis(data_structure=data_structure, assimilation=A)()
