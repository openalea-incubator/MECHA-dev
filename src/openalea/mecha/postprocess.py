"""
MECHA's section-scale results from a solution (doc/equations.rst): the soil uptake and the radial
conductivity kr (``Mecha.standard_water_flow``), and the axial conductances by Poiseuille's law
(``Mecha.calculate_axial_conductance``), with the legacy's operations and summation orders, so that they are exact.
The legacy's module imports pylab's names (``from pylab import *``): its ``sum`` is numpy's, a pairwise summation,
emulated here on arrays laid out as the legacy's.
"""
import numpy as np

# The saps' viscosities (hPa s), the defaults of MechaHydraulics' xylem_viscosity and phloem_viscosity
VISCOSITY_XYLEM = 1.3076E-05          # water at 10 °C (1.3076E-3 Pa s), the legacy's
VISCOSITY_PHLOEM = 1.7E-05            # phloem sap (1.7E-3 Pa s, Ross-Elliott et al. 2017), the legacy's


def soil_uptake(geo, soil, psi, psi_soil) -> float:
    """
    The section's water uptake from the soil (cm³ d⁻¹, positive into the root): Σ K_soil (ψ_soil − ψ) over the
    border walls, then the border junctions, in the legacy's order (its wall ids, then its rebuilt junction ids).
    *soil* and *psi*: per local node of the section; *psi_soil*: one value, or one per local node.
    """
    walls = geo.walls[geo.border_wall[geo.walls]]
    junctions = geo.junction_order[geo.border_junction[geo.junction_order]]
    nodes = np.r_[walls, junctions]
    psi_soil = np.asarray(psi_soil, dtype=float)
    q = -soil[nodes] * (psi[nodes] - (psi_soil[nodes] if psi_soil.ndim else psi_soil))
    return float(np.sum(q))


def radial_conductivity(uptake, psi_soil, psi_axial, perimeter, height) -> float:
    """kr (cm hPa⁻¹ d⁻¹): the uptake per unit potential difference and root surface (perimeter (cm) × height (µm))."""
    return uptake / (psi_soil - psi_axial) / perimeter / height / 1.0E-04


def poiseuille(area, height, viscosity):
    """Poiseuille conductances (cm³ hPa⁻¹ d⁻¹) of conduits of cross-section *area* (µm²) over *height* (µm), arrays."""
    return area ** 2 / (8 * 3.141592 * height * viscosity / 3600 / 24) * 1.0E-12


def _poiseuille(area, height, viscosity) -> float:
    """One conduit's axial conductance, as the legacy writes it (Python scalars: area ** 2 is libm's pow)."""
    return float(area) ** 2 / (8 * 3.141592 * height * viscosity / 3600 / 24) * 1.0E-12


def axial_conductances(geo, height, barrier, measured=None,
                       viscosities=(VISCOSITY_XYLEM, VISCOSITY_PHLOEM)) -> tuple:
    """
    (Kx, Kx_phloem) (cm⁴ hPa⁻¹ d⁻¹): Σ of the conduits' Poiseuille conductances × height / 1e4, the xylem vessels'
    (barrier > 0) and the sieve tubes' (barrier > 0) or protosieve cells' (barrier 0), each in cell order; a conduit
    with a *measured* specific conductance (per local node, cm⁴ hPa⁻¹ d⁻¹, NaN: Poiseuille's) takes it (MECHA's
    Kax_source 2). Kx is 0 at barrier 0 (no mature xylem: the legacy fails there, legacy e). *viscosities*: the
    xylem sap's and the phloem sap's (hPa s).
    """
    height = float(height)
    position = np.empty(geo.legacy_order.size, dtype=np.int64)
    position[geo.legacy_order] = np.arange(geo.legacy_order.size)

    def total(cells, viscosity):
        """numpy's sum of the legacy's per-node vector (its node ids: walls, junctions, cells), × height / 1e4."""
        K_axial = np.zeros(geo.legacy_order.size)
        for c in cells:
            given = np.nan if measured is None else float(measured[c])
            K_axial[position[c]] = given / (height / 1.0E04) if np.isfinite(given) else \
                _poiseuille(geo.cell_area[c], height, viscosity)
        return float(np.sum(K_axial)) * height / 1.0E04
    xylem, phloem = (float(viscosity) for viscosity in viscosities)
    if barrier > 0:
        return total(geo.typed["xylem"], xylem), total(geo.typed["sieve"], phloem)
    return 0., total(geo.typed["protosieve"], phloem)


def conduit_axial_conductances(group, sections: int, tissue, cell_area, height, barrier, measured=None,
                               viscosities=(VISCOSITY_XYLEM, VISCOSITY_PHLOEM)) -> tuple:
    """
    axial_conductances of condensed *sections* at once (their conduits are their kept nodes), from the conduits' own
    values, without the sections' geometry: per node its section (*group*: a position below *sections*, -1 for
    none), *tissue*, *cell_area* (mm²) and *measured*; per section its *height* (µm), *barrier* and *viscosities*
    (xylem, phloem: numbers or per section). (Kx, Kx_phloem) per section: the xylem vessels' and the sieve tubes'
    at barrier > 0, (0, the protosieve cells') at barrier 0.
    """
    from openalea.mecha.geometry import PROTOSIEVE_TYPES, SIEVE_TYPES, XYLEM_TYPES
    group = np.asarray(group, dtype=np.int64)
    tissue = np.asarray(tissue, dtype=object)
    area = np.asarray(cell_area, dtype=float) * 1.0E6                       # mm2 -> µm2, as the geometry's
    measured = np.full(area.size, np.nan) if measured is None else np.asarray(measured, dtype=float)
    height = np.broadcast_to(np.asarray(height, dtype=float), (sections,))
    barrier = np.broadcast_to(np.asarray(barrier), (sections,))
    xylem, phloem = (np.broadcast_to(np.asarray(viscosity, dtype=float), (sections,)) for viscosity in viscosities)
    on = group >= 0
    at = np.where(on, group, 0)

    def total(cells, viscosity):
        h = height[at]
        K = np.where(np.isfinite(measured), measured / (h / 1.0E04),
                     area ** 2 / (8 * 3.141592 * h * viscosity[at] / 3600 / 24) * 1.0E-12)
        summed = np.bincount(at[cells & on], weights=K[cells & on], minlength=sections)
        return summed * height / 1.0E04
    mature = barrier > 0
    Kx = np.where(mature, total(np.isin(tissue, XYLEM_TYPES), xylem), 0.)
    Kx_phloem = np.where(mature, total(np.isin(tissue, SIEVE_TYPES), phloem),
                         total(np.isin(tissue, PROTOSIEVE_TYPES), phloem))
    return Kx, Kx_phloem


def transmembrane_layers(data_structure, segment) -> "pd.DataFrame":
    """
    The section *segment*'s standard transmembrane flows by layer row (MECHA's ``uptake_layer_plus``, ``_minus``,
    ``stf_layer_plus``, ``_minus``), from MechaHydraulics' standard_flow, standard_transmembrane_fraction and
    membrane_layer: per row, the membranes' flows into their cells (cm³ d⁻¹) summed where positive and where negative,
    and their fractions likewise.
    """
    import pandas as pd
    from openalea.mecha.geometry import section_parts
    _, edges = section_parts(data_structure)[segment]
    layer = np.asarray(data_structure.get("membrane_layer"))[edges].astype(np.int64)
    fraction = np.asarray(data_structure.get("standard_transmembrane_fraction"))[edges]
    uptake = np.asarray(data_structure.get("standard_uptake"))[list(data_structure.entity_ids("SubOrgan")).index(segment)]
    flow = fraction * uptake
    on = layer >= 0
    n = int(layer[on].max()) + 1 if on.any() else 0

    def by_row(values):
        return np.bincount(layer[on], weights=values[on], minlength=n)
    return pd.DataFrame({"layer": np.arange(n), "uptake_plus": by_row(np.maximum(flow, 0.)),
                         "uptake_minus": by_row(np.minimum(flow, 0.)),
                         "fraction_plus": by_row(np.maximum(fraction, 0.)),
                         "fraction_minus": by_row(np.minimum(fraction, 0.))})


def transmembrane_cells(data_structure, segment) -> "pd.DataFrame":
    """
    The section *segment*'s standard transmembrane fractions by protoplast (MECHA's ``stf_cell_plus``, ``_minus``):
    per cell (its DataStructure node), its membranes' fractions summed where positive and where negative.
    """
    import pandas as pd
    from openalea.mecha.geometry import section_parts
    nodes, edges = section_parts(data_structure)[segment]
    view = data_structure.to_graph_view()
    compartment_type = np.asarray(data_structure.get("compartment_type"))
    on = np.asarray(data_structure.get("membrane_layer"))[edges] >= 0
    fraction = np.asarray(data_structure.get("standard_transmembrane_fraction"))[edges][on]
    tail, head = view.tail[edges][on], view.head[edges][on]
    cell = np.where(compartment_type[tail] == 0, tail, head)
    cells = nodes[compartment_type[nodes] == 0]
    index = np.searchsorted(cells, cell)
    return pd.DataFrame({"node": cells,
                         "fraction_plus": np.bincount(index, weights=np.maximum(fraction, 0.), minlength=cells.size),
                         "fraction_minus": np.bincount(index, weights=np.minimum(fraction, 0.), minlength=cells.size)})


def axial_layers(mecha, segment) -> "pd.DataFrame":
    """
    The section *segment*'s standard axial flows by layer row (MECHA's ``flow_xyl_layer``, barrier > 0, and
    ``flow_sieve_layer``, barrier 0 and the sieve tubes' at barrier > 0), from a solved MechaHydraulics *mecha*: per
    row of its conduits' ranks (legacy_rows), the water entering the section from the axial boundary (cm³ d⁻¹;
    negative: leaving it, the xylem's uptake), K (ψ_axial − ψ) and the flow conditions' shares.
    """
    import pandas as pd
    from openalea.mecha.osmotic import legacy_rows
    data_structure = mecha.data_structure
    nodes, _, geo = mecha.section_geometries()[segment]
    psi = np.asarray(data_structure.get("standard_psi"), dtype=float)[nodes]
    entering = (np.asarray(data_structure.get("axial_boundary_conductance"), dtype=float)[nodes]
                * (np.asarray(data_structure.get("standard_axial_psi"), dtype=float)[nodes] - psi)
                + np.asarray(data_structure.get("standard_axial_inflow"), dtype=float)[nodes])
    rank_to_row, _, _ = legacy_rows(geo.n_layer, geo.layer_dist)
    n = int(np.nanmax(rank_to_row)) + 1
    barrier = int(np.asarray(data_structure.get("barrier"))[nodes[0]])
    xylem = geo.xylem_cells if barrier > 0 else np.zeros(0, dtype=np.int64)
    phloem = geo.sieve_cells if barrier > 0 else geo.protophloem_cells

    def by_row(cells):
        rows = rank_to_row[geo.cell_rank[cells]].astype(np.int64)
        return np.bincount(rows, weights=entering[cells], minlength=n)
    return pd.DataFrame({"layer": np.arange(n), "xylem": by_row(xylem), "phloem": by_row(phloem)})


def flow_decomposition(presets, hydraulics, solutes) -> dict:
    """
    The water's flows of a solved step split by what drives them (the reactions' post_sim.flow_decomposition,
    dcd2da6), from its components (MechaOsmoticPresets, MechaHydraulics, MechaSolutes on one DataStructure, run).
    The water problem is affine in the transpiration and the osmotic potentials, so its flows are the sum of
        base           no transpiration, the presets' osmotic potentials only (the untracked solutes', the
                       boundary's terms: the collar, the soil, the Kelvin walls' offset),
        transpiration  the transpiration's (with the presets' potentials), minus base,
        osmotic        the sucrose's −R T c the water was solved with (the step's start sucrose in a lagged step,
                       its end's at a fixed point and in MechaWaterAndSolutes' coupled steady state; without
                       transpiration), minus base.
    *hydraulics* and *solutes* may be one MechaWaterAndSolutes: its parts are then solved by its plant problem
    alone (its rates, then _plant_problem), the coupled solve not run again.
    Returns {part: flows (per edge, cm³ d⁻¹)}, {f"peclet_{part}": the edges' Péclet numbers, the part's flow × the
    carried fraction over the diffusion conductance (NaN: none)}, {f"mean_peclet_{part}": per section, weighted by
    the sucrose's flows (as MechaSolutes' mean_peclet)} and "closure", max |F − Σ parts| / max |F|. The presets' and
    the hydraulics' variables are put back as they were solved.
    """
    from openalea.mecha.water_and_solutes import MechaWaterAndSolutes
    coupled = isinstance(hydraulics, MechaWaterAndSolutes)
    data_structure = hydraulics.data_structure
    view = data_structure.to_graph_view()
    transpiration = np.asarray(data_structure.get("leaf_transpiration"), dtype=float).copy()
    sucrose_potential = np.asarray(data_structure.get("sucrose_osmotic_potential"), dtype=float).copy()
    solved_with = np.asarray(data_structure.get("osmotic_potential"), dtype=float).copy()   # the water's (lagged)
    total = np.asarray(data_structure.get("flow"), dtype=float).copy()
    solved = {name: np.array(data_structure.get(name), copy=True) for component in (presets, hydraulics, solutes)
              for name, spec in component.variable_specs.items()
              if spec.role == "state_variable" and data_structure.has(name)}

    def flows(with_transpiration, osmotic_potential):
        data_structure.set("leaf_transpiration", transpiration if with_transpiration else np.zeros_like(transpiration))
        data_structure.set("osmotic_potential", osmotic_potential)
        if coupled:
            hydraulics._call(stages=("rate",))
            hydraulics._plant_problem()
        else:
            hydraulics()
        return np.asarray(data_structure.get("flow"), dtype=float).copy()

    try:
        data_structure.set("sucrose_osmotic_potential", np.zeros_like(sucrose_potential))
        presets()                                                   # the presets' potentials, without the sucrose's
        baseline = np.asarray(data_structure.get("osmotic_potential"), dtype=float).copy()
        if coupled:                                                 # the coupled sucrose's (its end's)
            solved_with = baseline + sucrose_potential
        base = flows(False, baseline)
        parts = {"base": base, "transpiration": flows(True, baseline) - base,
                 "osmotic": flows(False, solved_with) - base}
    finally:                                     # the step as it was solved, exactly
        data_structure.set("leaf_transpiration", transpiration)
        data_structure.set("sucrose_osmotic_potential", sucrose_potential)
        for name, values in solved.items():
            data_structure.set(name, values)
    J = np.asarray(data_structure.get("sucrose_flux"), dtype=float)
    De = np.asarray(data_structure.get("diffusion_conductance"), dtype=float)
    carried = np.asarray(data_structure.get("carried_fraction"), dtype=float)
    owner = data_structure.owner("SubOrgan")[view.tail]
    sections = data_structure.entity_ids("SubOrgan").size
    out = dict(parts)
    for name, flow in parts.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            peclet = np.where(De > 0, flow * carried / De, np.nan)
        counted = np.isfinite(peclet) & (J != 0) & (owner >= 0)
        weight = np.bincount(owner[counted], weights=np.abs(J[counted]), minlength=sections)
        signed = np.bincount(owner[counted], weights=np.abs(J[counted]) * np.abs(peclet[counted])
                             * np.sign(J[counted] * peclet[counted]), minlength=sections)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"peclet_{name}"], out[f"mean_peclet_{name}"] = peclet, np.where(weight > 0, signed / weight, np.nan)
    out["closure"] = float(np.max(np.abs(total - sum(parts.values()))) / (np.max(np.abs(total)) or 1.))
    return out
