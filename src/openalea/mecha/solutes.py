"""
MECHA's solutes (doc/equations.rst): sucrose, mobile, and starch, immobile, on the liquid network of every
section (protoplasts, walls, junctions; not the air nodes, nor the roots' air spaces: root_air_space_solutes), from
the reactions branch's transport (``SoluteTransport``, ``MultiSoluteTransport``, its needle simulations), in implicit
Euler.

    presets = MechaOsmoticPresets(data_structure=data_structure)   # the osmotic baseline, + the solutes' −R T c on the cells
    mecha = MechaHydraulics(data_structure=data_structure)         # the water flows, the diffusion factors, the volumes
    solutes = MechaSolutes(data_structure=data_structure)          # one transport step per time step, on the water's flows

Per node and time step (dt, days): C V (c − c_prev) / dt = T c + K V c − k V c + s, with C the storage fraction
(storage_fraction_wall, _cell; the reactions' C_wall, C_cell), k the first-order loss (k_decay; their k_deg), and
  T c        the Scharfetter–Gummel fluxes along the liquid edges: per edge, its diffusion conductance D_e (the
             apoplastic, symplastic and membrane factors of MechaHydraulics × their diffusivities) and its advective
             flow F (the water's flow, × (1 − σ) on the membranes and on a Casparian band's wall edges:
             Kedem–Katchalsky), P = F / D_e, the flow from tail to head D_e (B(−P) c_tail − B(P) c_head),
             B(x) = x / (eˣ − 1); upwind where D_e = 0
  K          the sucrose ⇄ starch reaction (d⁻¹), in the cells only (Q-U4)
  s          the sources (sucrose_source, mol d⁻¹: photosynthesis), and the sinks (Dirichlet at c_sink): the
             phloem-loading cells (Strasburger cells, else phloem) and the xylem
  and the liquid boundary (develop's conserve_boundary; solute_boundary_advection 1): the water a node exchanges
             with the outside of its section's liquid network (the soil, the axial boundaries and junctions), its
             flows' residual on the liquid and vapour edges, carries out the node's concentration where it leaves and
             brings c_boundary where it enters. Water leaving as vapour (the air spaces' walls, the pores) is an edge
             of that balance, not the boundary: it leaves its solutes behind.
The reactions' problems not ported (doc/legacy.rst): r1 (the osmotic flow counted twice), r2 (σ on the wrong
membrane end), r3 (two σ: here the membranes' one), r4 (starch in the walls), r12 (solutes along the vapour edges).
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import bmat, csgraph, csr_matrix, diags

from openalea.metafspm.coupling.component import input_variable, state_variable
from openalea.metafspm.solve.decorator import (boundary_set, graph_jacobian, graph_output, graph_system, node_balance,
                                                rate, totalstate)

from openalea.mecha.component import (SCALES, MechaSections, _doc, _p, _wall_air_flow, _wall_air_jacobian,
                                      junction_wall_mean)
from openalea.mecha.geometry import (AIR_LINK, INTERCELLULAR_TYPES, MEMBRANE, PLASMODESMATA, STOMATAL, WALL_AIR,
                                     WALL_PATH, XYLEM_CGROUPS)

GAS_CONSTANT = 8.314E4          # hPa cm³ mol⁻¹ K⁻¹ (van't Hoff with c in mol cm⁻³: π in hPa)
SECONDS_PER_DAY = 86400.
# the coupled steady state's balances, each over its node's total conductance (constant during the solve): the water's
# in hPa, the sucrose's in µmol cm⁻³ (× 1e6), so that one tolerance bounds the potentials and the concentrations
SUCROSE_RESIDUAL_SCALE = 1e6


def _row_scales(B, conductance, air_tail_conductance, air_head_conductance, soil_conductance,
                axial_boundary_conductance, diffusion_conductance, decay_rate):
    """(water, sucrose): each node's total water conductance (its edges', its boundaries'), and its total diffusion
    conductance and loss rate (cm³ d⁻¹; 1 where none), that the coupled balances are divided by."""
    water = (np.asarray(abs(B) @ (conductance + air_tail_conductance + air_head_conductance)).reshape(-1)
             + soil_conductance + axial_boundary_conductance)
    return np.where(water > 0, water, 1.), sucrose_row_scale(B, diffusion_conductance, decay_rate)


def sucrose_row_scale(B, diffusion_conductance, decay_rate):
    """Each node's total diffusion conductance and loss rate (cm³ d⁻¹; 1 where none), over SUCROSE_RESIDUAL_SCALE:
    a coupled steady state's sucrose balance divided by it is in µmol cm⁻³."""
    sucrose = np.asarray(abs(B) @ diffusion_conductance).reshape(-1) + decay_rate
    return np.where(sucrose > 0, sucrose, 1.) / SUCROSE_RESIDUAL_SCALE


def bernoulli(x):
    """B(x) = x / (eˣ − 1), elementwise, as the reactions' ``_bernoulli``: Taylor below |x| 1e-10, its limits
    beyond |x| 700."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small, low, high = np.abs(x) < 1e-10, x < -700.0, x > 700.0
    middle = ~(small | low | high)
    out[small] = 1.0 - x[small] / 2.0 + x[small] * x[small] / 12.0
    out[low] = -x[low]
    out[high] = 0.0
    out[middle] = x[middle] / np.expm1(x[middle])
    return out


def bernoulli_derivative(x):
    """B'(x) = B(x) (1 − B(x)) / x − B(x), elementwise (from B' = B / x − B eˣ / (eˣ − 1)): −1/2 + x/6 below |x|
    1e-3, its limits beyond |x| 700 (0, −1)."""
    x = np.asarray(x, dtype=float)
    small, low, high = np.abs(x) < 1e-3, x < -700.0, x > 700.0
    middle = np.where(small | low | high, 1.0, x)
    Bx = bernoulli(middle)
    return np.select([small, low, high], [-0.5 + x / 6.0, -1.0, 0.0], Bx * (1.0 - Bx) / middle - Bx)


def weight_derivatives(De, F, upwind=False):
    """The derivatives (∂a/∂F, ∂b/∂F) of edge_weights' (a, b) in the edge's advective flow F: −B'(−P), B'(P) with
    Scharfetter–Gummel; the indicators of F > 0 and −(F < 0) upwind."""
    De, F = np.asarray(De, dtype=float), np.asarray(F, dtype=float)
    diffusive = (De > 0.0) & ~np.asarray(upwind, dtype=bool)
    P = np.divide(F, De, out=np.zeros_like(F), where=diffusive)
    return (np.where(diffusive, -bernoulli_derivative(-P), (F > 0).astype(float)),
            np.where(diffusive, bernoulli_derivative(P), -(F < 0).astype(float)))


def coupled_flow(B, psi, sucrose, conductance, reflection_coefficient, osmotic_baseline, osmotic_slope,
                 air_tail_conductance, air_head_conductance, air_offset):
    """The water's flow along each edge at the potentials *psi* and the concentrations *sucrose*: K (Δψ + σ Δπ),
    π = the baseline − R T c on the cells (osmotic_slope; the baseline of a junction the mean of its walls', for
    the Casparian bands' wall edges), plus the wall–air edges' linearised Kelvin flows."""
    pi = osmotic_baseline - osmotic_slope * sucrose
    drop = np.asarray(B.T @ psi).reshape(-1) + reflection_coefficient * np.asarray(B.T @ pi).reshape(-1)
    return conductance * drop + _wall_air_flow(B, psi, air_tail_conductance, air_head_conductance, air_offset)


def liquid_boundary_exchange(incidence, flow, counted, liquid):
    """
    (outflow, inflow) per node (cm³ d⁻¹, ≥ 0): the water each liquid node gives the boundary or takes from it, its
    net outflow along the *counted* edges (the liquid network's and the vapour edges) with its sign changed (develop's
    SoluteTransport._boundary_flux). Water leaving along a vapour edge is counted, so it is never the boundary's: the
    phase change leaves the solutes behind.
    """
    along_edges = np.asarray(incidence @ np.where(counted, np.asarray(flow, dtype=float), 0.)).ravel()
    return (np.where(liquid, np.maximum(-along_edges, 0.), 0.), np.where(liquid, np.maximum(along_edges, 0.), 0.))


def coupled_flow_derivatives(B, conductance, reflection_coefficient, osmotic_slope, air_tail_conductance,
                             air_head_conductance):
    """coupled_flow's derivatives (edges × nodes): in the potentials, and in the concentrations (through π)."""
    flow_psi = (diags(conductance) @ B.T + diags(air_tail_conductance) @ B.maximum(0).T
                - diags(air_head_conductance) @ (-B).maximum(0).T)
    flow_sucrose = -diags(conductance * reflection_coefficient) @ B.T @ diags(osmotic_slope)
    return flow_psi, flow_sucrose


def coupled_sucrose_balance(B, F, sucrose, diffusion_conductance, carried_fraction, upwind_edge, water_edge,
                            boundary_concentration, decay_rate, sucrose_source):
    """The steady sucrose's balance on the water's flows *F* (mol d⁻¹): B q + (k V + O) c − s − b, q the
    Scharfetter–Gummel (or upwind) fluxes of the solvent drag's flows, O and b the liquid boundary's outflow and the
    solute its inflow brings."""
    a, b = edge_weights(diffusion_conductance, carried_fraction * F, upwind_edge > 0)
    q = a * np.asarray(B.maximum(0).T @ sucrose).reshape(-1) - b * np.asarray((-B).maximum(0).T @ sucrose).reshape(-1)
    outflow, inflow = liquid_boundary_exchange(B, F, water_edge > 0, np.isfinite(boundary_concentration))
    return (np.asarray(B @ q).reshape(-1) + (decay_rate + outflow) * sucrose - sucrose_source
            - inflow * np.nan_to_num(boundary_concentration))


def coupled_sucrose_jacobian(B, F, sucrose, flow_psi, flow_sucrose, diffusion_conductance, carried_fraction,
                             upwind_edge, water_edge, boundary_concentration, decay_rate):
    """coupled_sucrose_balance's derivatives (nodes × nodes), in the potentials and in the concentrations: the
    fluxes' own, and through their weights' flows and the liquid boundary's exchange (piecewise linear in the
    flows' residual), the flows' derivatives *flow_psi*, *flow_sucrose* (coupled_flow_derivatives)."""
    tail, head = B.maximum(0), (-B).maximum(0)
    advective = carried_fraction * F
    a, b = edge_weights(diffusion_conductance, advective, upwind_edge > 0)
    da, db = weight_derivatives(diffusion_conductance, advective, upwind_edge > 0)
    c_tail = np.asarray(tail.T @ sucrose).reshape(-1)
    c_head = np.asarray(head.T @ sucrose).reshape(-1)
    through_flow = diags(carried_fraction * (da * c_tail - db * c_head))
    advected = np.isfinite(boundary_concentration)
    residual = np.asarray(B @ np.where(water_edge > 0, F, 0.)).reshape(-1)
    outflow, _ = liquid_boundary_exchange(B, F, water_edge > 0, advected)
    boundary = diags(np.where(advected, -(residual < 0).astype(float) * sucrose
                              - (residual > 0).astype(float) * np.nan_to_num(boundary_concentration), 0.)) @ B @ \
        diags((water_edge > 0).astype(float))
    in_psi = B @ through_flow @ flow_psi + boundary @ flow_psi
    in_sucrose = (B @ (diags(a) @ tail.T - diags(b) @ head.T) + diags(decay_rate + outflow)
                  + B @ through_flow @ flow_sucrose + boundary @ flow_sucrose)
    return in_psi, in_sucrose


def edge_weights(De, F, upwind=False):
    """
    The Scharfetter–Gummel weights (a, b) of each edge: its flow from tail to head is a c_tail − b c_head, with
    a = D_e B(−P), b = D_e B(P), P = F / D_e (B(−P) as the reactions' B(P) + P); upwind (a = max(F, 0), b = −min(F, 0))
    where D_e = 0. With *upwind* (a bool per edge), the upwind scheme: diffusion and donor-cell advection,
    a = D_e + max(F, 0), b = D_e − min(F, 0) (the reactions' ``scheme='upwind'``).
    """
    De, F = np.asarray(De, dtype=float), np.asarray(F, dtype=float)
    diffusive = (De > 0.0) & ~np.asarray(upwind, dtype=bool)
    P = np.divide(F, De, out=np.zeros_like(F), where=diffusive)
    Bp = bernoulli(P)
    Bm = Bp + P
    a = np.where(diffusive, De * Bm, De + np.maximum(F, 0.))
    b = np.where(diffusive, De * Bp, De - np.minimum(F, 0.))
    return a, b


def unreached_nodes(incidence, tail_weight, head_weight, loss, source, held, held_value,
                    relative_tolerance=1e-12):
    """
    The steady state's nodes no sucrose reaches, and its traps (the reactions' SoluteTransport._pin_unreached,
    dcd2da6), on one graph: the transport couples node i to node j where c_j enters i's balance by more than
    *relative_tolerance* × the largest coupling (a weaker coupling is round-off for the solver: a wall at d_apoplast
    ≈ 0). The sucrose reaches the nodes downstream of a *source* (mol d⁻¹, ≠ 0) or of a *held* node at a
    *held_value* ≠ 0; it can leave a node upstream of a held node or of a *loss* (cm³ d⁻¹ > 0: the first-order loss,
    the boundary's outflow). Returns (unreached, trap):
    the nodes not held that no sucrose reaches (their steady concentration 0), and those it reaches without being
    able to leave (no steady state: it accumulates without bound).
    """
    B = csr_matrix(incidence)
    transport = (B @ diags(tail_weight) @ B.maximum(0).T - B @ diags(head_weight) @ (-B).maximum(0).T).tocsr()
    feeding = -(transport - diags(transport.diagonal()))                  # feeding[i, j] > 0: c_j enters i's balance
    feeding.eliminate_zeros()
    n = B.shape[0]
    held = np.asarray(held, dtype=bool)
    seeds = (np.asarray(source) != 0) | (held & (np.asarray(held_value) != 0))
    if feeding.nnz == 0:
        return ~held & ~seeds, np.zeros(n, dtype=bool)
    coupled = (feeding > relative_tolerance * float(abs(feeding.data).max())).astype(np.int8).tocsr()

    def reach(adjacency, seeds):
        """The nodes reached from *seeds* along *adjacency* (adjacency[i, j]: from i to j), the seeds included."""
        found = np.zeros(n, dtype=bool)
        if seeds.size:
            labels = csgraph.breadth_first_order(_with_super_node(adjacency, seeds), n, directed=True,
                                                 return_predecessors=False)
            found[labels[labels < n]] = True
        return found

    reached = reach(coupled.T.tocsr(), np.flatnonzero(seeds))                      # from j to the i it feeds
    exits = np.flatnonzero(held | (np.asarray(loss) > 0))
    drained = reach(coupled, exits)                                                 # back from the exits
    return ~held & ~reached, reached & ~drained & ~held


def _with_super_node(adjacency, seeds):
    """*adjacency* with a node n linked to every seed (one breadth-first search from all of them)."""
    n = adjacency.shape[0]
    row = csr_matrix((np.ones(seeds.size), (np.zeros(seeds.size, dtype=np.int64), seeds)), shape=(1, n))
    return bmat([[adjacency, csr_matrix((n, 1))], [row, csr_matrix((1, 1))]], format="csr")


def membrane_permeation(lipid, aquaporin, aquaporin_factor, lamella_resistance, d_apoplast) -> np.ndarray:
    """
    The membranes' permeability to the solute from their structure (cm d⁻¹; NaN where neither *lipid* nor *aquaporin*,
    the permeabilities through the bilayer and through the aquaporins, is given: the diffusivity's path): P = lipid +
    aquaporin × the cell's *aquaporin_factor*, in series with the suberin lamella where the face has one, of
    permeability *d_apoplast* / *lamella_resistance* (the walls' diffusivity over the lamella's thickness, as its
    conductivity relative to kw): 1 / (1 / P + lamella_resistance / d_apoplast) (PR #67's membrane_pd).
    """
    lipid, aquaporin = np.asarray(lipid, dtype=float), np.asarray(aquaporin, dtype=float)
    given = np.isfinite(lipid) | np.isfinite(aquaporin)
    permeability = np.nan_to_num(lipid) + np.nan_to_num(aquaporin) * aquaporin_factor
    with np.errstate(divide="ignore", invalid="ignore"):
        in_series = 1. / (1. / permeability + lamella_resistance / d_apoplast)
    permeability = np.where(permeability > 0, np.where(lamella_resistance > 0, in_series, permeability), 0.)
    return np.where(given, permeability, np.nan)


@dataclass
class MechaSolutes(MechaSections):
    """
    Sucrose and starch in the liquid network of the sections. Inputs: MechaHydraulics' water flows,
    diffusion factors and volumes, the membranes' reflection coefficients (the "Osmotic" role: MechaOsmoticPresets),
    the photosynthetic sources (role "Photosynthesis"). Outputs: the concentrations, the sucrose's osmotic
    potential −R T c on the cells (the presets add it to their baseline), and the sucrose leaving through the held
    nodes (held_solute_flux).
    """
    # ── Inputs ──
    flow: float = input_variable(**_doc("cm3 d-1", "the water's flow along the edge (MechaHydraulics' plant problem)"),
                                 by="Hydraulics", default=0., scale=SCALES.Connection, location="edge",
                                 kind="non_inertial_extensive")
    standard_flow: float = input_variable(**_doc("cm3 d-1", "the water's flow along the edge in MechaHydraulics' "
                                                           "standard problem (solute_flows 2)"),
                                          by="Hydraulics", default=0., scale=SCALES.Connection, location="edge",
                                          kind="non_inertial_extensive")
    apoplastic_diffusion_factor: float = input_variable(**_doc("cm", "MechaHydraulics'"), by="Hydraulics",
                                                        default=0., scale=SCALES.Connection, location="edge",
                                                        kind="non_inertial_intensive")
    symplastic_diffusion_factor: float = input_variable(**_doc("cm", "MechaHydraulics'"), by="Hydraulics",
                                                        default=0., scale=SCALES.Connection, location="edge",
                                                        kind="non_inertial_intensive")
    membrane_diffusion_factor: float = input_variable(**_doc("cm", "MechaHydraulics'"), by="Hydraulics",
                                                      default=0., scale=SCALES.Connection, location="edge",
                                                      kind="non_inertial_intensive")
    membrane_permeation_surface: float = input_variable(**_doc("cm2", "MechaHydraulics'"), by="Hydraulics",
                                                        default=0., scale=SCALES.Connection, location="edge",
                                                        kind="non_inertial_intensive")
    lamella_diffusion_resistance: float = input_variable(**_doc("cm", "MechaHydraulics'"), by="Hydraulics",
                                                         default=0., scale=SCALES.Connection, location="edge",
                                                         kind="non_inertial_intensive")
    aquaporin_factor: float = input_variable(**_doc("adim", "a protoplast's aquaporin activity relative to its "
                                                            "tissue's (MechaHydraulics' input: the aquaporins' share "
                                                            "of its membranes' permeability)"),
                                             by="Regulation", default=1., scale=SCALES.Compartment, location="node",
                                             kind="non_inertial_intensive")
    node_volume: float = input_variable(**_doc("cm3", "MechaHydraulics'"), by="Hydraulics", default=0.,
                                        scale=SCALES.Compartment, location="node",
                                        kind="non_inertial_extensive")
    vapour_node: float = input_variable(**_doc("", "1 on the air nodes (MechaHydraulics')"), by="Hydraulics",
                                        default=0., scale=SCALES.Compartment, location="node",
                                        kind="descriptor")
    boundary_node: float = input_variable(**_doc("", "1 on the nodes the plant problem's boundary exchanges water "
                                                     "with (MechaHydraulics')"), by="Hydraulics", default=1.,
                                          scale=SCALES.Compartment, location="node", kind="descriptor")
    standard_boundary_node: float = input_variable(**_doc("", "1 on the nodes the standard problem's boundary "
                                                              "exchanges water with (MechaHydraulics')"),
                                                   by="Hydraulics", default=1., scale=SCALES.Compartment,
                                                   location="node", kind="descriptor")
    reflection_coefficient: float = input_variable(**_doc("", "the membrane's reflection coefficient, a Casparian "
                                                              "band's on its wall edges"), by="Osmotic",
                                                   default=0., scale=SCALES.Connection, location="edge",
                                                   kind="non_inertial_intensive")
    osmotic_potential: float = input_variable(**_doc("hPa", "the nodes' osmotic potential (MechaOsmoticPresets': its "
                                                            "baseline + the sucrose's −R T c on the cells)"),
                                              by="Osmotic", default=0., scale=SCALES.Compartment, location="node",
                                              kind="non_inertial_intensive")
    conductance: float = input_variable(**_doc("cm3 hPa-1 d-1", "MechaHydraulics' (solute_solve 2)"), by="Hydraulics",
                                        default=0., scale=SCALES.Connection, location="edge",
                                        kind="non_inertial_intensive")
    soil_conductance: float = input_variable(**_doc("cm3 hPa-1 d-1", "MechaHydraulics'"), by="Hydraulics",
                                             default=0., scale=SCALES.Compartment, location="node",
                                             kind="non_inertial_extensive")
    standard_soil_psi: float = input_variable(**_doc("hPa", "MechaHydraulics'"), by="Hydraulics", default=0.,
                                              scale=SCALES.Compartment, location="node",
                                              kind="non_inertial_intensive")
    axial_boundary_conductance: float = input_variable(**_doc("cm3 hPa-1 d-1", "MechaHydraulics'"), by="Hydraulics",
                                                       default=0., scale=SCALES.Compartment, location="node",
                                                       kind="non_inertial_extensive")
    standard_axial_psi: float = input_variable(**_doc("hPa", "MechaHydraulics'"), by="Hydraulics", default=0.,
                                               scale=SCALES.Compartment, location="node",
                                               kind="non_inertial_intensive")
    standard_axial_inflow: float = input_variable(**_doc("cm3 d-1", "MechaHydraulics'"), by="Hydraulics",
                                                  default=0., scale=SCALES.Compartment, location="node",
                                                  kind="non_inertial_extensive")
    standard_elongation_sink: float = input_variable(**_doc("cm3 d-1", "MechaHydraulics'"), by="Hydraulics",
                                                     default=0., scale=SCALES.Compartment, location="node",
                                                     kind="non_inertial_extensive")
    standard_psi: float = input_variable(**_doc("hPa", "MechaHydraulics' standard problem's (the coupled steady "
                                                     "state's first guess)"),
                                         by="Hydraulics", default=0., scale=SCALES.Compartment, location="node",
                                         kind="non_inertial_intensive")
    in_standard_problem: float = input_variable(**_doc("", "MechaHydraulics'"), by="Hydraulics", default=0.,
                                                scale=SCALES.Compartment, location="node",
                                                kind="descriptor")
    air_tail_conductance: float = input_variable(**_doc("cm3 hPa-1 d-1", "MechaHydraulics'"), by="Hydraulics",
                                                 default=0., scale=SCALES.Connection, location="edge",
                                                 kind="non_inertial_intensive")
    air_head_conductance: float = input_variable(**_doc("cm3 hPa-1 d-1", "MechaHydraulics'"), by="Hydraulics",
                                                 default=0., scale=SCALES.Connection, location="edge",
                                                 kind="non_inertial_intensive")
    air_offset: float = input_variable(**_doc("cm3 d-1", "MechaHydraulics'"), by="Hydraulics", default=0.,
                                       scale=SCALES.Connection, location="edge",
                                       kind="non_inertial_intensive")
    sucrose_source: float = input_variable(**_doc("mol d-1", "sucrose produced in the node (photosynthesis)"),
                                           by="Photosynthesis", default=0., scale=SCALES.Compartment,
                                           location="node", kind="non_inertial_extensive")

    fixed_sucrose: float = input_variable(**_doc("mol cm-3", "a sucrose concentration held on the node: a source or a "
                                                             "sink given by the experiment (develop's boundary "
                                                             "conditions; NaN: free)"),
                                          by="Solutes", default=float("nan"), scale=SCALES.Compartment,
                                          location="node", kind="non_inertial_intensive")

    # ── Parameters (per plant) ──
    d_apoplast: float = _p("cm2 d-1", "sucrose's diffusivity in the walls", 0.1)
    d_plasmodesmata: float = _p("cm2 d-1", "sucrose's diffusivity through the plasmodesmata", 0.5)
    d_membrane: float = _p("cm2 d-1", "sucrose's passive diffusivity across the membranes (over the distance from the "
                                      "wall to the cell's centre; replaced by the membranes' permeability where "
                                      "membrane_lipid_permeability or membrane_aquaporin_permeability is given)",
                           1.0E-6)
    membrane_lipid_permeability: float = _p("cm d-1", "the membranes' permeability to sucrose through their lipid "
                                                      "bilayer: with membrane_aquaporin_permeability, a membrane's "
                                                      "permeability is this + the aquaporins' × its cell's "
                                                      "aquaporin_factor, in series with its suberin lamella's "
                                                      "(suberin_model 1), × its surface (PR #67's membrane_pd; NaN: "
                                                      "0 with the aquaporins' given, else d_membrane's path)",
                                            float("nan"))
    membrane_aquaporin_permeability: float = _p("cm d-1", "the membranes' permeability to sucrose through their "
                                                          "aquaporins, at aquaporin_factor 1 (NaN: 0 with the lipids' "
                                                          "given, else d_membrane's path)", float("nan"))
    k_starch_synthesis: float = _p("d-1", "the cells' sucrose → starch rate", 0.)
    k_starch_degradation: float = _p("d-1", "the cells' starch → sucrose rate", 0.)
    c_sink: float = _p("mol cm-3", "the sucrose concentration of the sinks (phloem loading, xylem)", 0.)
    solute_sinks: float = _p("", "the sinks held at c_sink: 1 the phloem-loading cells (Strasburger, else phloem) and "
                                 "the xylem (the reactions' needle), 0 none (only the nodes of fixed_sucrose)", 1.)
    storage_fraction_wall: float = _p("adim", "the fraction of a wall's (or junction's) volume storing sucrose (the "
                                              "reactions' C_wall)", 1.)
    storage_fraction_cell: float = _p("adim", "the fraction of a protoplast's volume storing sucrose (the reactions' "
                                              "C_cell)", 1.)
    k_decay: float = _p("d-1", "sucrose's first-order loss on every liquid node (degradation, consumption: the "
                               "reactions' and develop's k_deg)", 0.)
    solute_boundary_advection: float = _p("", "the liquid water leaving a section's liquid network (soil, axial "
                                              "boundaries) carries its solutes out, entering water brings c_boundary: "
                                              "1 (develop's conserve_boundary), 0 none (the reactions branch's)", 1.)
    c_boundary: float = _p("mol cm-3", "the sucrose concentration of the liquid water entering from the boundary", 0.)
    solute_temperature: float = _p("K", "the temperature of van't Hoff's law", 298.15)
    solute_pathway: float = _p("", "the network the solutes move in: 1 the whole liquid network, 2 the apoplast only "
                                   "(walls and junctions, along the walls), 3 the symplast only (protoplasts, through "
                                   "the plasmodesmata): the reactions' modes 'full', 'apo', 'sym'", 1.)
    root_air_space_solutes: float = _p("", "the roots' air spaces (intercellular cells off the vapour path, "
                                           "conductance.root_air_spaces): 1 they hold no solute, out of the solutes' "
                                           "nodes and edges as a needle's air spaces (the water entering them leaves "
                                           "its solutes behind); 2 liquid nodes as the cells (the legacy's, for the "
                                           "comparisons: doc/legacy.rst, d24)", 1.)
    solute_scheme: float = _p("", "the transport's discretisation: 1 Scharfetter–Gummel, 2 upwind (diffusion and "
                                  "donor-cell advection, the reactions' default)", 1.)
    solute_theta: float = _p("adim", "the time step's implicitness θ: 1 implicit Euler, 0.5 Crank–Nicolson, 0 explicit "
                                     "Euler (the transport, reactions, loss and boundary outflow weighed θ at the "
                                     "step's end, 1 − θ at its start)", 1.)
    solute_solve: float = _p("", "1 one transport step per time step, on the water flows given (flow or "
                                 "standard_flow); 2 the steady state of the sucrose coupled with the standard problem's "
                                 "water (its osmotic potentials −R T c), each section alone, solved by Newton (the "
                                 "reactions' coupled_water_solute_solve; no starch); 3 the steady state on the water "
                                 "flows given (develop's SoluteTransport.solve without a time step: the transport, "
                                 "the loss and the boundary; no starch)", 1.)
    solute_flows: float = _p("", "the water flows carrying the solutes: 1 the plant problem's (flow), 2 the standard "
                                 "problem's (standard_flow: the legacy's standard_solute_flux, each section alone)", 1.)

    # ── State variables ──
    sucrose: float = state_variable(**_doc("mol cm-3", "sucrose concentration (liquid nodes)"), default=0.,
                                    scale=SCALES.Compartment, location="node", kind="intensive", weight="liquid_volume")
    starch: float = state_variable(**_doc("mol cm-3", "starch concentration (sucrose equivalents; cells)"),
                                   default=0., scale=SCALES.Compartment, location="node",
                                   kind="intensive", weight="liquid_volume")
    sucrose_sink: float = state_variable(**_doc("", "1 on the nodes held at a concentration: the sinks (the "
                                                    "phloem-loading cells, Strasburger, else phloem, and the xylem: "
                                                    "solute_sinks 1) and the nodes of fixed_sucrose"),
                                         default=0., scale=SCALES.Compartment, location="node",
                                         kind="descriptor")
    sucrose_sink_value: float = state_variable(**_doc("mol cm-3", "the held concentration (fixed_sucrose, else "
                                                                  "c_sink)"),
                                               default=0., scale=SCALES.Compartment, location="node",
                                               kind="non_inertial_intensive")
    liquid_node: float = state_variable(**_doc("", "1 on the nodes the solutes are solved on (the liquid nodes of "
                                                   "their pathway; not the roots' air spaces: "
                                                   "root_air_space_solutes)"), default=0.,
                                        scale=SCALES.Compartment, location="node", kind="descriptor")
    steady_node: float = state_variable(**_doc("", "1 on the nodes of the steady state on given flows (solute_solve "
                                                   "3)"), default=0., scale=SCALES.Compartment, location="node",
                                        kind="descriptor")
    unreached_node: float = state_variable(**_doc("", "1 on the steady state's nodes no sucrose reaches (solute_solve "
                                                      "3: no source upstream, along couplings above 1e-12 of the "
                                                      "largest), held at 0"), default=0.,
                                           scale=SCALES.Compartment, location="node", kind="descriptor")
    coupled_node: float = state_variable(**_doc("", "1 on the nodes of the sections solving the coupled steady state "
                                                    "(solute_solve 2)"), default=0., scale=SCALES.Compartment,
                                         location="node", kind="descriptor")
    solute_node: float = state_variable(**_doc("", "1 on the liquid nodes of the solutes' pathway (the coupled steady "
                                                   "state's sucrose nodes)"), default=0.,
                                        scale=SCALES.Compartment, location="node", kind="descriptor")
    coupled_psi: float = state_variable(**_doc("hPa", "the water potential of the coupled steady state (the standard "
                                                      "problem's, with the sucrose's osmotic potentials)"),
                                        default=0., scale=SCALES.Compartment, location="node",
                                        kind="non_inertial_intensive", weight="liquid_volume")
    coupled_flow: float = state_variable(**_doc("cm3 d-1", "the water's flow along the edge in the coupled steady "
                                                           "state"),
                                         default=0., scale=SCALES.Connection, location="edge",
                                         kind="non_inertial_intensive")
    osmotic_baseline: float = state_variable(**_doc("hPa", "the osmotic potential driving the water without the "
                                                           "sucrose's (its −R T c removed from the cells'; a "
                                                           "junction's the mean of its walls')"),
                                             default=0., scale=SCALES.Compartment, location="node",
                                             kind="non_inertial_intensive", weight="liquid_volume")
    osmotic_slope: float = state_variable(**_doc("hPa cm3 mol-1", "R T on the liquid cells (π = baseline − R T c), 0 "
                                                                  "elsewhere"),
                                          default=0., scale=SCALES.Compartment, location="node",
                                          kind="descriptor")
    diffusion_conductance: float = state_variable(**_doc("cm3 d-1", "the edge's diffusion conductance D_e on the "
                                                                    "solutes' edges (0 elsewhere)"),
                                                  default=0., scale=SCALES.Connection, location="edge",
                                                  kind="non_inertial_intensive")
    carried_fraction: float = state_variable(**_doc("adim", "the fraction of the water's flow advecting the solute: "
                                                            "1 − σ on the membranes and the wall edges (a Casparian "
                                                            "band's σ), 1 on the plasmodesmata, 0 elsewhere"),
                                             default=0., scale=SCALES.Connection, location="edge",
                                             kind="descriptor")
    upwind_edge: float = state_variable(**_doc("", "1 on the edges of the upwind scheme (solute_scheme 2)"),
                                        default=0., scale=SCALES.Connection, location="edge",
                                        kind="descriptor")
    water_edge: float = state_variable(**_doc("", "1 on the edges counted in the liquid boundary's balance (the "
                                                  "water's liquid and vapour edges)"),
                                       default=0., scale=SCALES.Connection, location="edge",
                                       kind="descriptor")
    boundary_concentration: float = state_variable(**_doc("mol cm-3", "c_boundary on the nodes whose boundary water "
                                                                      "carries solutes (NaN: none, "
                                                                      "solute_boundary_advection 0)"),
                                                   default=np.nan, scale=SCALES.Compartment, location="node",
                                                   kind="non_inertial_intensive")
    implicit_weight: float = state_variable(**_doc("adim", "the time step's θ (solute_theta)"), default=1.,
                                            scale=SCALES.Compartment, location="node",
                                            kind="descriptor")
    tail_weight: float = state_variable(**_doc("cm3 d-1", "Scharfetter–Gummel: the solute's flow from tail to head "
                                                         "is tail_weight c_tail − head_weight c_head"),
                                        default=0., scale=SCALES.Connection, location="edge",
                                        kind="non_inertial_intensive")
    head_weight: float = state_variable(**_doc("cm3 d-1", "see tail_weight"), default=0., scale=SCALES.Connection,
                                        location="edge", kind="non_inertial_intensive")
    storage_volume: float = state_variable(**_doc("cm3", "the node's volume storing sucrose: its volume × its storage "
                                                         "fraction"),
                                           default=0., scale=SCALES.Compartment, location="node",
                                           kind="non_inertial_extensive")
    decay_rate: float = state_variable(**_doc("cm3 d-1", "k_decay × V on the liquid nodes"), default=0.,
                                       scale=SCALES.Compartment, location="node",
                                       kind="non_inertial_extensive")
    boundary_outflow: float = state_variable(**_doc("cm3 d-1", "the liquid water the node gives the boundary (its "
                                                              "solute leaves with it; solute_boundary_advection 1)"),
                                             default=0., scale=SCALES.Compartment, location="node",
                                             kind="non_inertial_extensive")
    boundary_source: float = state_variable(**_doc("mol d-1", "the solute the water entering from the boundary brings "
                                                              "(× c_boundary)"),
                                            default=0., scale=SCALES.Compartment, location="node",
                                            kind="non_inertial_extensive")
    synthesis_rate: float = state_variable(**_doc("cm3 d-1", "k_starch_synthesis × V on the cells (0 elsewhere)"),
                                           default=0., scale=SCALES.Compartment, location="node",
                                           kind="non_inertial_extensive")
    degradation_rate: float = state_variable(**_doc("cm3 d-1", "k_starch_degradation × V on the cells"),
                                             default=0., scale=SCALES.Compartment, location="node",
                                             kind="non_inertial_extensive")
    sucrose_osmotic_potential: float = state_variable(**_doc("hPa", "−R T c on the cells (van't Hoff; 0 elsewhere)"),
                                                      default=0., scale=SCALES.Compartment, location="node",
                                                      kind="non_inertial_intensive", weight="liquid_volume")
    sucrose_flux: float = state_variable(**_doc("mol d-1", "the sucrose's flow along the edge, tail to head, at the "
                                                           "step's end (diffusion and advection)"),
                                         default=0., scale=SCALES.Connection, location="edge",
                                         kind="non_inertial_intensive")
    peclet_number: float = state_variable(**_doc("adim", "the edge's Péclet number: its advecting flow (the water's, "
                                                         "× the carried fraction) over its diffusion conductance, "
                                                         "signed tail to head (NaN: no diffusion)"),
                                          default=np.nan, scale=SCALES.Connection, location="edge",
                                          kind="non_inertial_intensive")
    mesophyll_sucrose: float = state_variable(**_doc("mol cm-3", "the section's mean sucrose in its mesophyll cells "
                                                                 "(by volume; NaN: no mesophyll)"),
                                              default=np.nan, scale=SCALES.SubOrgan, kind="non_inertial_intensive")
    sink_uptake: float = state_variable(**_doc("mol d-1", "the sucrose the section's sinks take (held_solute_flux "
                                                          "summed over them)"),
                                        default=0., scale=SCALES.SubOrgan, kind="non_inertial_extensive")
    plasmodesmata_loading_fraction: float = state_variable(**_doc("adim", "the share of the sucrose entering the "
                                                                          "sinks through plasmodesmata (NaN: none "
                                                                          "enters)"),
                                                           default=np.nan, scale=SCALES.SubOrgan,
                                                           kind="non_inertial_intensive")
    stored_sucrose: float = state_variable(**_doc("mol", "the sucrose the section holds on its free liquid nodes"),
                                           default=0., scale=SCALES.SubOrgan, kind="non_inertial_extensive")
    sucrose_turnover: float = state_variable(**_doc("d", "stored_sucrose / sink_uptake: the sucrose's mean residence "
                                                         "time in the section (NaN: no uptake)"),
                                             default=np.nan, scale=SCALES.SubOrgan, kind="non_inertial_intensive")
    loading_resistance: float = state_variable(**_doc("d cm-3", "(mesophyll_sucrose − c_sink) / sink_uptake: the "
                                                                "concentration drop from the mesophyll to the sinks "
                                                                "per sucrose exported (NaN: no uptake)"),
                                               default=np.nan, scale=SCALES.SubOrgan, kind="non_inertial_intensive")
    mean_peclet: float = state_variable(**_doc("adim", "the section's Péclet number weighted by the sucrose's flows: "
                                                       "Σ |J| |Pe| sign(J Pe) / Σ |J| (> 0: the sucrose moves with the "
                                                       "water, < 0: against it)"),
                                        default=np.nan, scale=SCALES.SubOrgan, kind="non_inertial_intensive")
    held_solute_flux: float = state_variable(**_doc("mol d-1", "the net sucrose flux leaving the liquid network "
                                                               "through a held node (fixed_sucrose, the sinks) at "
                                                               "the step's end: what its reservoir takes to hold it "
                                                               "(negative: gives); its transport, reactions, loss and "
                                                               "liquid boundary, its storage not counted (develop's "
                                                               "SoluteTransport.boundary_flux); 0 elsewhere"),
                                             default=0., scale=SCALES.Compartment, location="node",
                                             kind="non_inertial_extensive")

    @rate(include_inactive=True)
    def _tail_weight(self, compartment_type, flow, standard_flow, reflection_coefficient, apoplastic_diffusion_factor,
                     symplastic_diffusion_factor, membrane_diffusion_factor, membrane_permeation_surface,
                     lamella_diffusion_resistance, aquaporin_factor, membrane_lipid_permeability,
                     membrane_aquaporin_permeability, node_volume, vapour_node, boundary_node,
                     standard_boundary_node, cgroup, tissue,
                     network_path, osmotic_potential, sucrose_osmotic_potential, in_standard_problem, standard_psi,
                     coupled_psi, fixed_sucrose, d_apoplast, d_plasmodesmata, d_membrane, k_starch_synthesis,
                     k_starch_degradation, c_sink, solute_boundary_advection, c_boundary, storage_fraction_wall,
                     storage_fraction_cell, k_decay, solute_pathway, solute_theta, solute_solve, solute_temperature,
                     solute_sinks, solute_scheme, solute_flows, root_air_space_solutes) \
            -> tuple[np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray,
                     str, np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray, str,
                     np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray,
                     str, np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray,
                     str, np.ndarray]:
        """Each liquid edge's Scharfetter–Gummel weights; the sinks; the cells' reaction rates; the storage and the
        first-order loss; the liquid boundary's exchanges. The parameters come at the nodes (the step's first argument's
        location); an edge takes its tail's (its plant's)."""
        data_structure = self.data_structure
        view = data_structure.to_graph_view()
        tail = view.tail
        P_edge = {name: np.asarray(values, dtype=float)[tail] for name, values in
                  (("d_apoplast", d_apoplast), ("d_plasmodesmata", d_plasmodesmata), ("d_membrane", d_membrane),
                   ("membrane_lipid_permeability", membrane_lipid_permeability),
                   ("membrane_aquaporin_permeability", membrane_aquaporin_permeability))}
        P_node = {name: np.asarray(values, dtype=float) for name, values in (
            ("k_starch_synthesis", k_starch_synthesis), ("k_starch_degradation", k_starch_degradation),
            ("c_sink", c_sink), ("solute_boundary_advection", solute_boundary_advection), ("c_boundary", c_boundary),
            ("storage_fraction_wall", storage_fraction_wall), ("storage_fraction_cell", storage_fraction_cell),
            ("k_decay", k_decay), ("solute_pathway", solute_pathway), ("solute_theta", solute_theta),
            ("solute_solve", solute_solve), ("solute_temperature", solute_temperature),
            ("solute_sinks", solute_sinks), ("solute_flows", solute_flows))}
        edge_pathway = np.asarray(solute_pathway)[tail]
        upwind = np.asarray(solute_scheme)[tail] == 2
        compartment_type = np.asarray(compartment_type)
        water = np.asarray(vapour_node) == 0                               # the water's liquid nodes
        # the roots' air spaces hold no solute (root_air_space_solutes 1): not the solutes' nodes, their edges not
        # the solutes' (the water's still: the water entering them leaves its solutes behind)
        air_space = water & (compartment_type == 0) & np.isin(np.asarray(tissue, dtype=object), INTERCELLULAR_TYPES)
        solution = water & ~(air_space & (np.asarray(root_air_space_solutes) == 1))
        pathway = P_node["solute_pathway"]
        liquid = solution & ((pathway == 1) | ((pathway == 2) & (compartment_type != 0)) | ((pathway == 3) & (compartment_type == 0)))
        path = np.asarray(network_path)
        standard = np.asarray(solute_flows)[tail] == 2
        flow = np.where(standard, np.asarray(standard_flow, dtype=float), np.asarray(flow, dtype=float))
        on_water = water[view.tail] & water[view.head] & np.isin(path, (WALL_PATH, MEMBRANE, PLASMODESMATA))
        along = np.select([edge_pathway == 2, edge_pathway == 3], [path == WALL_PATH, path == PLASMODESMATA],
                          np.isin(path, (WALL_PATH, MEMBRANE, PLASMODESMATA)))
        on_liquid = liquid[view.tail] & liquid[view.head] & along
        cell_end = np.where(compartment_type[view.tail] == 0, view.tail, view.head)
        permeation = membrane_permeation(P_edge["membrane_lipid_permeability"],
                                         P_edge["membrane_aquaporin_permeability"],
                                         np.asarray(aquaporin_factor, dtype=float)[cell_end],
                                         np.asarray(lamella_diffusion_resistance, dtype=float), P_edge["d_apoplast"])
        De = (np.asarray(apoplastic_diffusion_factor) * P_edge["d_apoplast"]
              + np.asarray(symplastic_diffusion_factor) * P_edge["d_plasmodesmata"]
              + np.where(np.isfinite(permeation), permeation * np.asarray(membrane_permeation_surface),
                         np.asarray(membrane_diffusion_factor) * P_edge["d_membrane"]))
        # the solvent drag (Kedem–Katchalsky): through a membrane, and along a Casparian band's wall edges
        carried = np.where(np.isin(path, (MEMBRANE, WALL_PATH)), 1.0 - np.asarray(reflection_coefficient, dtype=float),
                           1.0)
        a, b = edge_weights(np.where(on_liquid, De, 0.), np.where(on_liquid, np.asarray(flow) * carried, 0.), upwind)
        fixed = np.asarray(fixed_sucrose, dtype=float)
        held = np.isfinite(fixed)
        sink = ((self._sinks(compartment_type, np.asarray(cgroup), np.asarray(tissue, dtype=object)) & (P_node["solute_sinks"] == 1))
                | held) & liquid
        coupled = (P_node["solute_solve"] == 2) & (np.asarray(in_standard_problem) > 0)
        transient = liquid & (P_node["solute_solve"] == 1)
        cell = (compartment_type == 0) & liquid
        volume = np.asarray(node_volume, dtype=float)
        # the liquid boundary: the water's network, whatever the solutes' pathway (the water crossing from it to the
        # other pathway leaves its solutes behind, as the vapour leaving does)
        counted = on_water | np.isin(path, (WALL_AIR, AIR_LINK, STOMATAL))
        # only where the water problem has a boundary: elsewhere its flows balance (their sum's round-off is no exchange)
        on_boundary = np.where(P_node["solute_flows"] == 2, np.asarray(standard_boundary_node),
                               np.asarray(boundary_node)) > 0
        advected = liquid & (P_node["solute_boundary_advection"] > 0) & on_boundary
        boundary_outflow, boundary_inflow = liquid_boundary_exchange(view.incidence, flow, counted, advected)
        return (a, "head_weight", b, "sucrose_sink", sink.astype(float),
                "sucrose_sink_value", np.where(held, fixed, P_node["c_sink"]),
                "liquid_node", transient.astype(float),
                "steady_node", (liquid & (P_node["solute_solve"] == 3)).astype(float), "implicit_weight", P_node["solute_theta"],
                # Newton's start: the standard problem's water, balanced (on the flows of an unbalanced guess the
                # steady sucrose has no solution: water converging on a node without an exit)
                "coupled_psi", np.where(coupled, np.asarray(standard_psi, dtype=float), np.asarray(coupled_psi)),
                "coupled_node", coupled.astype(float), "solute_node", liquid.astype(float),
                # a junction's: the mean of its walls' (the Casparian bands' drive, MechaHydraulics' _osmotic_drive)
                "osmotic_baseline", junction_wall_mean(view, compartment_type, path)
                @ (np.asarray(osmotic_potential, dtype=float) - np.asarray(sucrose_osmotic_potential, dtype=float)),
                "osmotic_slope", np.where(cell, GAS_CONSTANT * P_node["solute_temperature"], 0.),
                "diffusion_conductance", np.where(on_liquid, De, 0.),
                "carried_fraction", np.where(on_liquid, carried, 0.), "upwind_edge", upwind.astype(float),
                "water_edge", counted.astype(float),
                "boundary_concentration", np.where(advected, P_node["c_boundary"], np.nan),
                "synthesis_rate", np.where(cell, P_node["k_starch_synthesis"] * volume, 0.),
                "degradation_rate", np.where(cell, P_node["k_starch_degradation"] * volume, 0.),
                "storage_volume", volume * np.where(np.asarray(compartment_type) == 0, P_node["storage_fraction_cell"],
                                                    P_node["storage_fraction_wall"]),
                "decay_rate", np.where(liquid, P_node["k_decay"] * volume, 0.),
                "boundary_outflow", boundary_outflow, "boundary_source", boundary_inflow * P_node["c_boundary"])

    @rate(include_inactive=True)
    def _unreached_node(self, steady_node, tail_weight, head_weight, decay_rate, boundary_outflow, sucrose_source,
                        boundary_source, sucrose_sink, sucrose_sink_value) -> np.ndarray:
        """Per section, on the steady state's nodes (solute_solve 3), those no sucrose reaches, held at 0
        (unreached_nodes); a section where sucrose reaches nodes it cannot leave has no steady state: an error naming
        it and the nodes."""
        source = np.asarray(sucrose_source, dtype=float) + np.asarray(boundary_source, dtype=float)
        loss = np.asarray(decay_rate, dtype=float) + np.asarray(boundary_outflow, dtype=float)
        return self._unreached_by_section(np.asarray(steady_node) > 0, tail_weight, head_weight, loss, source,
                                          sucrose_sink, sucrose_sink_value, "solute_solve 3")

    def _unreached_by_section(self, steady, tail_weight, head_weight, loss, source, sucrose_sink, sucrose_sink_value,
                              solve):
        """Per section, on the *steady* nodes, those no sucrose reaches (unreached_nodes) as 1; an error naming the
        section and the nodes sucrose reaches but cannot leave (*solve*: the steady state's name, in the error)."""
        data_structure = self.data_structure
        view = data_structure.to_graph_view()
        out = np.zeros(steady.size)
        if not steady.any():
            return out
        B = view.incidence.tocsr()
        for segment, (nodes, edges, _) in self.section_geometries().items():
            nodes = nodes[steady[nodes]]
            if not nodes.size:
                continue
            inside = np.isin(view.tail[edges], nodes) & np.isin(view.head[edges], nodes)
            edges = edges[inside]
            unreached, trap = unreached_nodes(B[nodes][:, edges], np.asarray(tail_weight)[edges],
                                              np.asarray(head_weight)[edges], loss[nodes], source[nodes],
                                              np.asarray(sucrose_sink)[nodes] > 0,
                                              np.asarray(sucrose_sink_value)[nodes])
            if trap.any():
                ids = data_structure.entity_ids("node")[nodes[trap]]
                raise RuntimeError(f"{type(self).__name__}, section {segment}: no steady state ({solve}): the sucrose "
                                   f"reaches {int(trap.sum())} node(s) it cannot leave (e.g. {ids[:5].tolist()}), "
                                   "where it would accumulate without bound")
            out[nodes[unreached]] = 1.
        return out

    def _sinks(self, compartment_type, cgroup, tissue):
        """The reactions' needle sinks: per section, its Strasburger cells (cgroup 12) if it has any, else its phloem
        (cgroup 11); and its xylem (cgroup 13)."""
        out = np.zeros(compartment_type.size, dtype=bool)
        for nodes, _, _ in self.section_geometries().values():
            cells = nodes[compartment_type[nodes] == 0]
            strasburger = cells[(cgroup[cells] == 12) & (tissue[cells] == "Strasburger cell")]
            loading = strasburger if strasburger.size else cells[cgroup[cells] == 11]
            out[loading] = True
            out[cells[np.isin(cgroup[cells], XYLEM_CGROUPS[:1])]] = True
        return out

    @totalstate(include_inactive=True)
    def _sucrose_osmotic_potential(self, sucrose, compartment_type, vapour_node, solute_temperature) -> np.ndarray:
        """−R T c on the liquid cells (van't Hoff, the reactions' set_osmotic_from_concentration), after the transport
        step: the next water solve's."""
        T = np.asarray(solute_temperature, dtype=float)
        cells = (np.asarray(compartment_type) == 0) & (np.asarray(vapour_node) == 0)
        return np.where(cells, -GAS_CONSTANT * T * np.asarray(sucrose, dtype=float), 0.)

    @totalstate(include_inactive=True)
    def _sucrose_flux(self, sucrose, tail_weight, head_weight, coupled_node, coupled_flow, diffusion_conductance,
                      carried_fraction, upwind_edge) -> tuple[np.ndarray, str, np.ndarray]:
        """Each edge's sucrose flow at the step's end, q = a c_tail − b c_head (the weights of the coupled steady
        state's flows on its sections), and its Péclet number F / D_e: the advecting flow is a − b, in both schemes
        (Scharfetter–Gummel: B(−P) − B(P) = P)."""
        view = self.data_structure.to_graph_view()
        sucrose = np.asarray(sucrose, dtype=float)
        coupled_edge = (np.asarray(coupled_node) > 0)[view.tail]
        De = np.asarray(diffusion_conductance, dtype=float)
        coupled_tail, coupled_head = edge_weights(De, np.asarray(carried_fraction) * np.asarray(coupled_flow, dtype=float),
                                                  np.asarray(upwind_edge) > 0)
        a = np.where(coupled_edge, coupled_tail, tail_weight)
        b = np.where(coupled_edge, coupled_head, head_weight)
        with np.errstate(divide="ignore", invalid="ignore"):
            peclet = np.where(De > 0, (a - b) / De, np.nan)
        return a * sucrose[view.tail] - b * sucrose[view.head], "peclet_number", peclet

    @totalstate(include_inactive=True)
    def _held_solute_flux(self, sucrose, starch, sucrose_sink, sucrose_flux, synthesis_rate, degradation_rate,
                          decay_rate, boundary_outflow, boundary_source, sucrose_source, coupled_node, coupled_flow,
                          water_edge, boundary_concentration) -> np.ndarray:
        """On the held nodes, the balance their Dirichlet rows replace, with its sign changed: S + b − L(c, s) at the
        step's end (the coupled steady state's flows on its sections, without starch there)."""
        view = self.data_structure.to_graph_view()
        B = view.incidence
        sucrose, starch = np.asarray(sucrose, dtype=float), np.asarray(starch, dtype=float)
        coupled = np.asarray(coupled_node) > 0
        q = np.asarray(sucrose_flux, dtype=float)
        coupled_outflow, coupled_inflow = liquid_boundary_exchange(B, coupled_flow, np.asarray(water_edge) > 0,
                                                                   np.isfinite(boundary_concentration))
        outflow = np.where(coupled, coupled_outflow, boundary_outflow)
        inflow = np.where(coupled, coupled_inflow * np.nan_to_num(boundary_concentration), boundary_source)
        reactions = np.where(coupled, 0., np.asarray(synthesis_rate) * sucrose - np.asarray(degradation_rate) * starch)
        balance = (np.asarray(B @ q).reshape(-1) + reactions + (np.asarray(decay_rate) + outflow) * sucrose
                   - sucrose_source - inflow)
        return np.where(np.asarray(sucrose_sink) > 0, -balance, 0.)

    @totalstate(include_inactive=True)
    def _mesophyll_sucrose(self, sucrose, node_volume, tissue, compartment_type, liquid_node, steady_node,
                           coupled_node, solute_node, sucrose_sink, sucrose_sink_value, held_solute_flux,
                           sucrose_flux, peclet_number, network_path) \
            -> tuple[np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray, str, np.ndarray,
                     str, np.ndarray]:
        """Each section's steady-state diagnostics (the reactions' _steady_metrics, dcd2da6; at any step, the
        instant's): its mean mesophyll sucrose, its sinks' uptake and its plasmodesmata share, the sucrose it stores
        on its free nodes, their turnover, the loading resistance (the drop from the mesophyll to the sinks' c_sink per
        sucrose exported), the flux-weighted Péclet number."""
        data_structure = self.data_structure
        view = data_structure.to_graph_view()
        c, V = np.asarray(sucrose, dtype=float), np.asarray(node_volume, dtype=float)
        solved = ((np.asarray(liquid_node) > 0) | (np.asarray(steady_node) > 0) | (np.asarray(solute_node) > 0))
        sink = (np.asarray(sucrose_sink) > 0) & solved
        free = solved & ~sink
        per_section = lambda values: data_structure.map_to(np.asarray(values, dtype=float), "node", "SubOrgan", "sum")
        mesophyll = solved & (np.asarray(compartment_type) == 0) & (np.asarray(tissue, dtype=object) == "mesophyll")
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = per_section(np.where(mesophyll, V * c, 0.)) / per_section(np.where(mesophyll, V, 0.))
            c_sink = per_section(np.where(sink, sucrose_sink_value, 0.)) / per_section(sink)
        uptake = per_section(np.where(sink, held_solute_flux, 0.))
        stored = per_section(np.where(free, V * c, 0.))
        J = np.asarray(sucrose_flux, dtype=float)
        into = np.where(~sink[view.tail] & sink[view.head], J, 0.) - np.where(sink[view.tail] & ~sink[view.head], J, 0.)
        through_plasmodesmata = np.where(np.asarray(network_path) == PLASMODESMATA, into, 0.)
        owner = data_structure.owner("SubOrgan")[view.tail]
        sections = data_structure.entity_ids("SubOrgan").size
        edge_sum = lambda values: np.bincount(owner[owner >= 0], weights=np.asarray(values)[owner >= 0],
                                              minlength=sections)
        entering, by_plasmodesmata = edge_sum(into), edge_sum(through_plasmodesmata)
        Pe = np.asarray(peclet_number, dtype=float)
        counted = np.isfinite(Pe) & (J != 0)
        weight = np.where(counted, np.abs(J), 0.)
        signed = np.where(counted, np.abs(J) * np.abs(np.nan_to_num(Pe)) * np.sign(J * np.nan_to_num(Pe)), 0.)
        with np.errstate(divide="ignore", invalid="ignore"):
            exported = uptake > 0
            return (mean, "sink_uptake", uptake,
                    "plasmodesmata_loading_fraction", np.where(entering > 0, by_plasmodesmata / entering, np.nan),
                    "stored_sucrose", stored, "sucrose_turnover", np.where(exported, stored / uptake, np.nan),
                    "loading_resistance", np.where(exported, (mean - c_sink) / uptake, np.nan),
                    "mean_peclet", np.where(edge_sum(weight) > 0, edge_sum(signed) / edge_sum(weight), np.nan))

    @graph_system(node_unknowns=["sucrose", "starch"], solver="newton", transient=True, max_iterations=3, absolute_tolerance=1e-14,
                  schedule_as="state", where={"liquid_node": ">0"})
    class _transport:
        """The θ method on the liquid nodes (implicit Euler with θ = 1): C V (c − c_prev) / dt + θ L(c, s) + (1 − θ)
        L(c_prev, s_prev) − S − b = 0 for the sucrose, L(c, s) = B q(c) + K V c − K' V s + k V c + O c (C V its storage
        volume, O the boundary's outflow, b the solute its inflow brings), V (s − s_prev) / dt + θ (K' V s − K V c) +
        (1 − θ) (K' V s_prev − K V c_prev) = 0 for the starch."""

        @node_balance(field="sucrose")
        def _sucrose(self, sucrose, starch, tail_weight, head_weight, storage_volume, synthesis_rate, degradation_rate,
                     decay_rate, sucrose_source, boundary_outflow, boundary_source, implicit_weight):
            B = self.graph_view.incidence

            def operator(c, s):
                q = tail_weight * np.asarray(B.maximum(0).T @ c).reshape(-1) - \
                    head_weight * np.asarray((-B).maximum(0).T @ c).reshape(-1)
                return (np.asarray(B @ q).reshape(-1) + (synthesis_rate + decay_rate + boundary_outflow) * c
                        - degradation_rate * s)
            previous_sucrose, previous_starch = self.previous("sucrose"), self.previous("starch")
            return (storage_volume * (sucrose - previous_sucrose) / (self.step_duration / SECONDS_PER_DAY)
                    + implicit_weight * operator(sucrose, starch)
                    + (1. - implicit_weight) * operator(previous_sucrose, previous_starch)
                    - sucrose_source - boundary_source)

        @node_balance(field="starch")
        def _starch(self, sucrose, starch, node_volume, synthesis_rate, degradation_rate, implicit_weight):
            previous_sucrose, previous_starch = self.previous("sucrose"), self.previous("starch")
            return (node_volume * (starch - previous_starch) / (self.step_duration / SECONDS_PER_DAY)
                    + implicit_weight * (degradation_rate * starch - synthesis_rate * sucrose)
                    + (1. - implicit_weight) * (degradation_rate * previous_starch - synthesis_rate * previous_sucrose))

        sinks = boundary_set(where={"sucrose_sink": ">0"}, condition="dirichlet", value="sucrose_sink_value",
                             field="sucrose")

        @graph_jacobian
        def _jacobian(self, tail_weight, head_weight, node_volume, storage_volume, synthesis_rate, degradation_rate,
                      decay_rate, boundary_outflow, implicit_weight):
            B = self.graph_view.incidence
            days = self.step_duration / SECONDS_PER_DAY
            theta = diags(implicit_weight)
            transport = B @ diags(tail_weight) @ B.maximum(0).T - B @ diags(head_weight) @ (-B).maximum(0).T
            return bmat([[diags(storage_volume / days)
                          + theta @ (transport + diags(synthesis_rate + decay_rate + boundary_outflow)),
                          theta @ diags(-degradation_rate)],
                         [theta @ diags(-synthesis_rate),
                          diags(node_volume / days) + theta @ diags(degradation_rate)]], format="csr")

    # ── The steady state on the water flows given (solute_solve 3) ──
    @graph_system(node_unknowns=["sucrose"], solver="newton", max_iterations=3, absolute_tolerance=1e-14, schedule_as="state",
                  where={"steady_node": ">0"})
    class _steady_transport:
        """The sucrose's steady state on the flows given (develop's SoluteTransport.solve without a time step, T c =
        −s): L(c) − S − b = 0, L(c) = B q(c) + k V c + O c (the transport, the first-order loss, the boundary's
        outflow; S the sources, b the solute the boundary's inflow brings), with the held concentrations."""

        @node_balance(field="sucrose")
        def _sucrose(self, sucrose, tail_weight, head_weight, decay_rate, sucrose_source, boundary_outflow,
                     boundary_source):
            B = self.graph_view.incidence
            q = tail_weight * np.asarray(B.maximum(0).T @ sucrose).reshape(-1) - \
                head_weight * np.asarray((-B).maximum(0).T @ sucrose).reshape(-1)
            return (np.asarray(B @ q).reshape(-1) + (decay_rate + boundary_outflow) * sucrose
                    - sucrose_source - boundary_source)

        sinks = boundary_set(where={"sucrose_sink": ">0"}, condition="dirichlet", value="sucrose_sink_value",
                             field="sucrose")
        unreached = boundary_set(where={"unreached_node": ">0"}, condition="dirichlet", value=0., field="sucrose")

        @graph_jacobian
        def _jacobian(self, tail_weight, head_weight, decay_rate, boundary_outflow):
            B = self.graph_view.incidence
            transport = B @ diags(tail_weight) @ B.maximum(0).T - B @ diags(head_weight) @ (-B).maximum(0).T
            return (transport + diags(decay_rate + boundary_outflow)).tocsr()

    # ── The steady state of the sucrose coupled with the standard problem's water (solute_solve 2) ──
    # tol: the water's scaled residuals (hPa) and the sucrose's (µmol cm⁻³): _row_scales
    @graph_system(node_unknowns=["coupled_psi", "sucrose"], solver="newton", max_iterations=30, absolute_tolerance=1e-10,
                  schedule_as="state", where={"coupled_node": ">0"})
    class _steady_coupled:
        """
        Each section's standard problem (MechaHydraulics': the soil, the axial boundary, the elongation sink) with the
        osmotic drives of π = baseline − R T c on its cells, and the steady sucrose on the water's flows: B q + (k V
        + O) c − s − b = 0 (q the Scharfetter–Gummel or upwind fluxes, O, b the liquid boundary's), c = 0 on the
        other nodes; each balance over its node's total conductance (_row_scales), so that the tolerance bounds
        potentials and concentrations. One Newton system, its Jacobian analytic: the flows' derivatives in ψ and, through π, in c; the
        weights', the boundary exchange's in the flows.
        """

        @node_balance(field="coupled_psi")
        def _water(self, coupled_psi, sucrose, conductance, reflection_coefficient, osmotic_baseline, osmotic_slope,
                   air_tail_conductance, air_head_conductance, air_offset, standard_elongation_sink, soil_conductance,
                   standard_soil_psi, axial_boundary_conductance, standard_axial_psi, standard_axial_inflow,
                   diffusion_conductance, decay_rate):
            """The water's balance with its boundaries (the soil's and the axial boundary's Robin terms, the axial
            flow's Neumann term), over the node's total conductance (hPa)."""
            B = self.graph_view.incidence
            F = coupled_flow(B, coupled_psi, sucrose, conductance, reflection_coefficient, osmotic_baseline,
                             osmotic_slope, air_tail_conductance, air_head_conductance, air_offset)
            inflow = (soil_conductance * (standard_soil_psi - coupled_psi)
                      + axial_boundary_conductance * (standard_axial_psi - coupled_psi)
                      + standard_axial_inflow)
            water, _ = _row_scales(B, conductance, air_tail_conductance, air_head_conductance, soil_conductance,
                                   axial_boundary_conductance, diffusion_conductance, decay_rate)
            return (np.asarray(B @ F).reshape(-1) + standard_elongation_sink - inflow) / water

        @node_balance(field="sucrose")
        def _sucrose(self, coupled_psi, sucrose, conductance, reflection_coefficient, osmotic_baseline, osmotic_slope,
                     air_tail_conductance, air_head_conductance, air_offset, diffusion_conductance, carried_fraction,
                     upwind_edge, water_edge, boundary_concentration, decay_rate, sucrose_source, solute_node,
                     soil_conductance, axial_boundary_conductance):
            """The sucrose's balance over the node's total diffusion conductance (µmol cm⁻³)."""
            B = self.graph_view.incidence
            F = coupled_flow(B, coupled_psi, sucrose, conductance, reflection_coefficient, osmotic_baseline,
                             osmotic_slope, air_tail_conductance, air_head_conductance, air_offset)
            balance = coupled_sucrose_balance(B, F, sucrose, diffusion_conductance, carried_fraction, upwind_edge,
                                              water_edge, boundary_concentration, decay_rate, sucrose_source)
            _, scale = _row_scales(B, conductance, air_tail_conductance, air_head_conductance, soil_conductance,
                                   axial_boundary_conductance, diffusion_conductance, decay_rate)
            return np.where(solute_node > 0, balance / scale, SUCROSE_RESIDUAL_SCALE * sucrose)

        sinks = boundary_set(where={"sucrose_sink": ">0"}, condition="dirichlet", value="sucrose_sink_value",
                             field="sucrose")

        @graph_jacobian
        def _jacobian(self, coupled_psi, sucrose, conductance, reflection_coefficient, osmotic_baseline,
                      osmotic_slope, air_tail_conductance, air_head_conductance, air_offset, diffusion_conductance,
                      carried_fraction, upwind_edge, water_edge, boundary_concentration, decay_rate, solute_node,
                      soil_conductance, axial_boundary_conductance):
            B = self.graph_view.incidence
            water, scale = _row_scales(B, conductance, air_tail_conductance, air_head_conductance, soil_conductance,
                                       axial_boundary_conductance, diffusion_conductance, decay_rate)
            scale = np.where(solute_node > 0, scale, 1. / SUCROSE_RESIDUAL_SCALE)
            F = coupled_flow(B, coupled_psi, sucrose, conductance, reflection_coefficient, osmotic_baseline,
                             osmotic_slope, air_tail_conductance, air_head_conductance, air_offset)
            flow_psi, flow_sucrose = coupled_flow_derivatives(B, conductance, reflection_coefficient, osmotic_slope,
                                                              air_tail_conductance, air_head_conductance)
            in_psi, in_sucrose = coupled_sucrose_jacobian(B, F, sucrose, flow_psi, flow_sucrose, diffusion_conductance,
                                                          carried_fraction, upwind_edge, water_edge,
                                                          boundary_concentration, decay_rate)
            solute_rows = diags((solute_node > 0).astype(float))
            sucrose_psi = solute_rows @ in_psi
            sucrose_sucrose = solute_rows @ in_sucrose + diags((solute_node <= 0).astype(float))
            water_psi = B @ flow_psi + diags(soil_conductance + axial_boundary_conductance)
            return bmat([[diags(1. / water) @ water_psi, diags(1. / water) @ B @ flow_sucrose],
                         [diags(1. / scale) @ sucrose_psi, diags(1. / scale) @ sucrose_sucrose]], format="csr")

        @graph_output("coupled_flow", location="edge")
        def _coupled_flow(self, coupled_psi, sucrose, conductance, reflection_coefficient, osmotic_baseline,
                          osmotic_slope, air_tail_conductance, air_head_conductance, air_offset):
            return coupled_flow(self.graph_view.incidence, coupled_psi, sucrose, conductance, reflection_coefficient,
                                osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance,
                                air_offset)
