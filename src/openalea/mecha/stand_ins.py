"""
Stand-ins for the models MECHA's inputs come from, until a plant model couples the real ones: each is a metafspm
component declaring, as its own state, an input of MechaHydraulics, computed from its parameters (set by the plant's
scenario, or by a Scene forcing of the same name):

    Development      the root sections' (segments and apices) apoplastic barriers (barrier, MECHA's maturity code) by their distance from
                     their axis' tip, in up to three zones: mature_barrier everywhere, but up to young_zone
                     (young_barrier) and up to tip_zone (tip_barrier) from the tip
    UniformSoil      a soil uniform around the roots: its water potential (soil_psi) and the bulk soil's conductance
                     on each soil node (soil_bulk_conductance)
    Transpiration    each transpiring organ's transpiration (leaf_transpiration): the plant's, shared equally by the
                     organs the anatomy gave a leaf surface (GRANAP's leaves, Adel's blades and sheaths), or a rate per
                     area (transpiration_rate) × each organ's green area
    Photosynthesis   the sucrose the sections' mesophyll produces (sucrose_source, MechaSolutes' input): the net
                     assimilation (a gas-exchange model's An, else the plant's assimilation) × each section's green
                     area, as sucrose, spread over its mesophyll cells by volume

    class RootHydraulics(CompositeModel):
        initiators = (RootAxis, GranapAnatomy)
        ...
        parts = {"anatomy": GranapAnatomy, "development": Development, "soil": UniformSoil,
                 "hydraulics": MechaHydraulics}

    planting([Planting()], RootHydraulics, {"tip_zone": 0., "tip_barrier": 0., "young_zone": 0.1,
                                            "mature_barrier": 3., "uniform_soil_psi": -1000.})
"""
from dataclasses import dataclass

import numpy as np

from openalea.metafspm.coupling.component import FunctionalComponent, input_variable, parameter, state_variable
from openalea.metafspm.solve.decorator import rate

from openalea.mecha.component import ROOT_LABELS, SCALES, _doc
from openalea.mecha.geometry import LEAF_SURFACE

SECONDS_PER_DAY = 86400.
WATER_MOLAR_VOLUME = 18.015                # cm³ mol⁻¹: liquid water's (M_w / ρ_w)
CARBONS_PER_SUCROSE = 12                   # C12H22O11


@dataclass
class Development(FunctionalComponent):
    """
    A root development model's stand-in: each root section's (a root segment's or apex's, ROOT_LABELS) apoplastic
    barriers (MECHA's maturity code) from its distance to its axis' tip, in three zones of its plant's parameters:
    the tip's (up to tip_zone), the young root's (up to young_zone), the mature root's beyond (without zones,
    mature_barrier on every root section). The shoot's segments keep the default, 1 (their mature xylem).
    """
    label: int = input_variable(**_doc("", "the segment's MTG label (the root sections: RootSegment, RootApex)"),
                                by="Architecture", default=0, scale=SCALES.SubOrgan, dtype="int", kind="descriptor")
    distance_from_tip: float = input_variable(**_doc("m", "the segment's distance from its axis' tip"),
                                              by="Architecture", default=0., scale=SCALES.SubOrgan, location="node",
                                              aggregation="broadcast", kind="intensive")
    tip_zone: float = parameter(**_doc("m", "the distance from the tip up to which the segments have tip_barrier "
                                            "(NaN: no tip zone)"), by="Development", default=float("nan"))
    tip_barrier: float = parameter(**_doc("", "the barriers near the tip (e.g. 0: none)"), by="Development",
                                   default=1.)
    young_zone: float = parameter(**_doc("m", "the distance from the tip up to which the other segments have "
                                              "young_barrier (NaN: no young zone)"), by="Development",
                                  default=float("nan"))
    young_barrier: float = parameter(**_doc("", "the barriers of the young root (e.g. 1: a Casparian strip)"),
                                     by="Development", default=1.)
    mature_barrier: float = parameter(**_doc("", "the barriers beyond the young zone (e.g. 3: a suberized "
                                                 "endodermis; every segment's without zones)"), by="Development",
                                      default=1.)
    barrier: float = state_variable(**_doc("", "the segment's apoplastic barriers (MECHA's maturity code: 0 none, 1 "
                                                 "endodermal Casparian strip, 2 + suberin with passage cells, 3 "
                                                 "endodermis fully suberized, 4-9 exodermis variants, 10 exodermis "
                                                 "suberized with a Casparian strip, 11 endodermis and exodermis "
                                                 "suberized and the sclerenchyma's walls lignified)"),
                                    default=1., scale=SCALES.SubOrgan, location="node", aggregation="broadcast",
                                    kind="descriptor")

    @rate(where={"label": ROOT_LABELS}, include_inactive=True)
    def _barrier(self, distance_from_tip, tip_zone, tip_barrier, young_zone, young_barrier, mature_barrier):
        """Each root section's code, by the zone its distance from the tip is in (an apex's: the tip's)."""
        distance = np.asarray(distance_from_tip, dtype=float)
        return np.where(distance <= tip_zone, tip_barrier, np.where(distance <= young_zone, young_barrier,
                                                                    mature_barrier))


def development_parameters(distances, barriers) -> dict:
    """Development's parameters giving each segment, at its distance from its tip, its barrier code; raises when two
    segments at one distance (a main root's and a lateral's) differ, or when the codes along the root make more than
    three zones (a single code: mature_barrier alone)."""
    codes = {}
    for distance, barrier in zip(distances, barriers):
        if codes.setdefault(float(distance), float(barrier)) != float(barrier):
            raise ValueError(f"barriers: the segments at {distance} m from their tips have different barriers "
                             f"({codes[float(distance)]:g} and {float(barrier):g}): a segment's barriers follow its "
                             "distance from its tip (Development)")
    zones = []                                         # [up to distance, code], from the tip
    for distance in sorted(codes):
        if zones and zones[-1][1] == codes[distance]:
            zones[-1][0] = distance
        else:
            zones.append([distance, codes[distance]])
    if len(zones) > 3:
        raise ValueError(f"barriers: {len(zones)} zones along the root ({[code for _, code in zones]} from the tip), "
                         "Development has three (tip, young, mature)")
    parameters = {"mature_barrier": zones[-1][1]}
    for (distance, code), (zone, barrier) in zip(zones[-2::-1], (("young_zone", "young_barrier"),
                                                                 ("tip_zone", "tip_barrier"))):
        parameters.update({zone: distance, barrier: code})
    return parameters


@dataclass
class UniformSoil(FunctionalComponent):
    """A soil model's stand-in: the soil uniform around every root section, at its plant's uniform_soil_psi, and the
    bulk soil's conductance on each section's soil node (MechaHydraulics' soil_boundary node_robin)."""
    uniform_soil_psi: float = parameter(**_doc("hPa", "the soil's water potential around the roots"), by="Soil",
                                        default=0.)
    uniform_soil_bulk_conductance: float = parameter(**_doc("cm3 hPa-1 d-1", "the bulk soil's conductance between a "
                                                            "root section's soil node and the soil"), by="Soil",
                                                     default=0.)
    soil_psi: float = state_variable(**_doc("hPa", "the soil's water potential around the Compartment"), default=0.,
                                     scale=SCALES.Compartment, location="node", kind="intensive",
                                     weight="liquid_volume")
    soil_bulk_conductance: float = state_variable(**_doc("cm3 hPa-1 d-1", "on a root section's soil node: the "
                                                         "conductance between it and the soil at soil_psi"),
                                                  default=0., scale=SCALES.Compartment, location="node",
                                                  kind="non_inertial_extensive")

    @rate(include_inactive=True)
    def _soil_psi(self, uniform_soil_psi, uniform_soil_bulk_conductance) -> dict:
        """The plant's values on every Compartment (its parameters come broadcast to them)."""
        return {"soil_psi": np.array(uniform_soil_psi, dtype=float),
                "soil_bulk_conductance": np.array(uniform_soil_bulk_conductance, dtype=float)}


@dataclass
class Transpiration(FunctionalComponent):
    """A transpiration model's stand-in: the plant's transpiration (its scenario's, or a Scene forcing of the same
    name, a time series), shared equally by its transpiring organs: those the anatomy gave a leaf surface (a
    Compartment of kind 3, GRANAP's for its leaf kinds: a leaf's elements, Adel's blades' and sheaths'), the organs
    whose transpiration MechaHydraulics takes as a Neumann flux on that surface. Given a rate per area
    (transpiration_rate), each transpiring organ transpires it over its green area (the architecture's, per section,
    summed), as liquid water."""
    compartment_type: float = input_variable(**_doc("", "the Compartment's kind (3: an organ's leaf surface, GRANAP's)"),
                                 by="Anatomy", default=0., scale=SCALES.Compartment, location="node",
                                 kind="descriptor")
    green_area: float = input_variable(**_doc("m2", "the section's green area (the architecture's: Adel's elements'; "
                                                    "transpiration_rate's)"),
                                       by="Architecture", default=0., scale=SCALES.SubOrgan, kind="extensive")
    transpiration: float = parameter(**_doc("cm3 d-1", "the plant's transpiration"), by="Transpiration", default=0.)
    transpiration_rate: float = parameter(**_doc("mmol m-2 s-1", "a transpiration per green area, in place of "
                                                                 "transpiration (NaN: the plant's transpiration)"),
                                          by="Transpiration", default=float("nan"))
    transpiring: float = state_variable(**_doc("", "1 on an organ the anatomy gave a leaf surface (it transpires), 0 "
                                                   "elsewhere"),
                                        default=0., scale=SCALES.Organ, location="Organ", kind="descriptor")
    leaf_transpiration: float = state_variable(**_doc("cm3 d-1", "the organ's transpiration (0: no leaf surface)"),
                                               default=0., scale=SCALES.Organ, location="Organ", kind="extensive")

    @rate(include_inactive=True)
    def _transpiring(self, compartment_type) -> dict:
        """The transpiring organs: those owning a leaf surface node (the anatomy's, so that it runs before)."""
        surface = (np.asarray(compartment_type) == LEAF_SURFACE).astype(float)
        return {"transpiring": (self.data_structure.map_to(surface, "node", "Organ", "sum") > 0).astype(float)}

    @rate(include_inactive=True)
    def _leaf_transpiration(self, transpiring, transpiration, transpiration_rate, green_area) -> dict:
        """Each transpiring organ's share of its plant's transpiration, or its transpiration_rate × its green area
        (mmol m⁻² s⁻¹ × m² → cm³ d⁻¹ of liquid water). The parameters come per Organ (the location of the step's
        output), each its plant's."""
        data_structure = self.data_structure
        leaf = np.asarray(transpiring) > 0
        leaves = data_structure.map_to(data_structure.map_to(leaf, "Organ", "Plant", "sum"), "Plant", "Organ", "broadcast")
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.asarray(transpiration, dtype=float) / leaves
        rate = np.asarray(transpiration_rate, dtype=float)
        area = data_structure.map_to(np.asarray(green_area, dtype=float), "SubOrgan", "Organ", "sum")
        per_area = rate * 1e-3 * WATER_MOLAR_VOLUME * SECONDS_PER_DAY * area
        return {"leaf_transpiration": np.where(leaf, np.where(np.isfinite(rate), per_area, share), 0.)}


@dataclass
class Photosynthesis(FunctionalComponent):
    """
    The sucrose a section's mesophyll produces from its net assimilation, MechaSolutes' sucrose_source (role
    Photosynthesis): the net CO₂ assimilation (a gas-exchange model's An, per section: cnwgrass' GasExchange; else
    its plant's assimilation) × the section's green area (the architecture's: Adel's elements'), its carbon as
    sucrose (12 per sucrose) × sucrose_carbon_fraction, the share exported as sucrose (1: all the fixed carbon, an
    upper bound; the starch MechaSolutes makes from it in the cells is not to be counted here), spread over the
    section's mesophyll cells by their volume (the reactions branch's _distribute_assimilates, b038c20): by their
    area, a protoplast's volume being its area × its section's height (MechaHydraulics' node_volume), so that it
    needs only the anatomy (and runs before the hydraulics, or with them in MechaWaterAndSolutes). A section
    assimilating without mesophyll raises.
    """
    tissue: object = input_variable(**_doc("", "the protoplast's tissue (None: a wall or a junction)"),
                                    by="Anatomy", scale=SCALES.Compartment, location="node", kind="descriptor")
    cell_area: float = input_variable(**_doc("mm2", "the protoplast's area in the section (0: apoplast)"),
                                      by="Anatomy", default=0., scale=SCALES.Compartment, location="node",
                                      kind="descriptor")
    green_area: float = input_variable(**_doc("m2", "the section's green area (the architecture's: Adel's elements')"),
                                       by="Architecture", default=0., scale=SCALES.SubOrgan, kind="extensive")
    An: float = input_variable(**_doc("µmol m-2 s-1", "the section's net CO2 assimilation (a gas-exchange model's; NaN: "
                                                      "its plant's assimilation)"),
                               by="GasExchange", default=float("nan"), scale=SCALES.SubOrgan, kind="intensive")
    assimilation: float = parameter(**_doc("µmol m-2 s-1", "the plant's net CO2 assimilation per green area, where no "
                                                           "gas-exchange model gives An"),
                                    by="Photosynthesis", default=0.)
    sucrose_carbon_fraction: float = parameter(**_doc("adim", "the share of the net assimilation exported as sucrose "
                                                              "(1: all of it, an upper bound)"),
                                               by="Photosynthesis", default=1.)
    sucrose_production: float = state_variable(**_doc("mol d-1", "the sucrose the section's mesophyll produces"),
                                               default=0., scale=SCALES.SubOrgan, kind="extensive")
    sucrose_source: float = state_variable(**_doc("mol d-1", "sucrose produced in the node (its share of its "
                                                             "section's, by volume (area), on the mesophyll cells)"),
                                           default=0., scale=SCALES.Compartment, location="node", kind="extensive")

    @rate(include_inactive=True)
    def _sucrose_production(self, An, assimilation, sucrose_carbon_fraction, green_area) -> np.ndarray:
        """µmol CO₂ m⁻² s⁻¹ × m² → mol of sucrose d⁻¹. The parameters come per SubOrgan, each its plant's."""
        net = np.asarray(An, dtype=float)
        net = np.where(np.isfinite(net), net, np.asarray(assimilation, dtype=float))
        return (net * np.asarray(green_area, dtype=float) * 1e-6 * SECONDS_PER_DAY
                * np.asarray(sucrose_carbon_fraction, dtype=float) / CARBONS_PER_SUCROSE)

    @rate(include_inactive=True)
    def _sucrose_source(self, sucrose_production, tissue, cell_area) -> np.ndarray:
        """Each section's production on its mesophyll cells, by volume: by area, the section's height the same for
        all its cells (conserved)."""
        data_structure = self.data_structure
        weight = np.where(np.asarray(tissue, dtype=object) == "mesophyll", np.asarray(cell_area, dtype=float), 0.)
        total = data_structure.map_to(weight, "node", "SubOrgan", "sum")
        production = np.asarray(sucrose_production, dtype=float)
        missing = (production != 0) & ~(total > 0)
        if missing.any():
            ids = data_structure.entity_ids("SubOrgan")[missing]
            raise ValueError(f"Photosynthesis: {int(missing.sum())} section(s) assimilating without mesophyll cells "
                             f"(e.g. SubOrgan {ids[:5].tolist()}): their sucrose has nowhere to go")
        with np.errstate(divide="ignore", invalid="ignore"):
            density = np.where(total > 0, production / total, 0.)
        return weight * data_structure.map_to(density, "SubOrgan", "node", "broadcast")
