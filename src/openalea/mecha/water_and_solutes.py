"""
The water and the sucrose of the plant problem solved together, at their coupled steady state: MechaHydraulics and
MechaSolutes composed (each keeps its declarations; MechaHydraulics' states are MechaSolutes' inputs), with one graph
system of their own.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import bmat, diags

from openalea.metafspm.solve.decorator import (actual, boundary_set, graph_jacobian, graph_output, graph_system,
                                                node_balance, rate, rescheduled, state)

from openalea.mecha.component import PLANT_WATER, MechaHydraulics
from openalea.mecha.solutes import (SUCROSE_RESIDUAL_SCALE, MechaSolutes, coupled_flow, coupled_flow_derivatives,
                                    coupled_sucrose_balance, coupled_sucrose_jacobian, edge_weights,
                                    liquid_boundary_exchange)


@dataclass
class MechaWaterAndSolutes(MechaHydraulics, MechaSolutes):
    """
    The plant problem's water and sucrose at their coupled steady state (the reactions branch's misco_steady.py, its
    JFNK on a needle): one Newton system in (ψ, c), the water's balance with the osmotic potentials π = baseline −
    R T c of its cells (MechaHydraulics' plant problem: its soil, collar and transpiration boundaries), and the
    sucrose's steady balance on those flows (MechaSolutes' steady state: the sinks held, the liquid boundary's
    exchange). For a needle in the light, whose water has only the plant problem (MechaSolutes' solute_solve 2 couples
    the sucrose with the roots' standard problem).

    Steps: MechaHydraulics' and MechaSolutes' (a dataclass of both, their names coherent: what MechaSolutes reads from
    "Hydraulics" is this component's own), except the solutes' solves on given flows and the standard problem's coupled
    solve (removed); the solutes' _tail_weight (the diffusion conductances, from the hydraulics' _conductance) after the
    hydraulics' rates; then, after the plant problem's water solve (Newton's start), the nodes no sucrose reaches on
    its flows (held at 0), and the coupled solve. Its outputs are the bases' names: psi, flow, sucrose, the flows'
    weights and the liquid boundary's exchange, the water potentials, so that the diagnostics (sucrose_flux, the
    sections' metrics) and postprocess read the coupled state. solute_solve must be 2 and solute_flows 1 (the plant
    problem's flows); the condensed plant solver is not available.
    """

    steps_removed = ("transport", "steady_transport", "steady_coupled", "unreached_node")

    # the solutes' weights and masks from the hydraulics' conductances of the step (after its rates)
    _tail_weight = rescheduled(MechaSolutes._tail_weight, actual, rate)

    @state(include_inactive=True)
    def _coupled_reach(self, flow, diffusion_conductance, carried_fraction, upwind_edge, water_edge,
                       boundary_concentration, decay_rate, sucrose_source, sucrose_sink, sucrose_sink_value,
                       solute_node, solute_solve, solute_flows) -> dict:
        """The liquid nodes no sucrose reaches on the plant problem's flows of the step (Newton's start), held at 0 in
        the coupled solve; an error where it reaches nodes it cannot leave, or for another solve than this class's."""
        if np.any(np.asarray(solute_solve) != 2) or np.any(np.asarray(solute_flows) != 1):
            raise ValueError("MechaWaterAndSolutes: the coupled steady state of the plant problem only (solute_solve 2, "
                             "solute_flows 1); MechaHydraulics and MechaSolutes for the other solves")
        if self.plant_solver == "condensed":
            raise ValueError("MechaWaterAndSolutes: the plant problem whole (plant_solver 'condensed' not available)")
        B = self.data_structure.to_graph_view().incidence
        F = np.asarray(flow, dtype=float)
        tail_weight, head_weight = edge_weights(diffusion_conductance, carried_fraction * F, upwind_edge > 0)
        outflow, inflow = liquid_boundary_exchange(B, F, water_edge > 0, np.isfinite(boundary_concentration))
        return {"unreached_node": self._unreached_by_section(
            np.asarray(solute_node) > 0, tail_weight, head_weight, np.asarray(decay_rate) + outflow,
            np.asarray(sucrose_source) + inflow * np.nan_to_num(boundary_concentration), sucrose_sink,
            sucrose_sink_value, "the coupled steady state")}

    # ── The plant problem's water and sucrose, coupled ──
    # tol: the water's balances in cm³ d⁻¹ (the plant problem's), the sucrose's in µmol d⁻¹ (× SUCROSE_RESIDUAL_SCALE,
    # one factor for all its rows). Each field's own Jacobian then keeps its diagonal the largest of its column (the
    # water's a conductance network's, the sucrose's a conserving transport's), so that SuperLU's partial pivoting
    # keeps to the diagonal more (scaled node by node, as _steady_coupled's per section, its factors fill ten to
    # thirty times more on a needle); its pivots kept on the diagonal (diagonal_pivoting: the cross terms K σ R T
    # still exceed the diagonal of nodes of small conductances: 1 s a solve against 25)
    @graph_system(node_unknowns=["psi", "sucrose"], solver="newton", max_iterations=30, absolute_tolerance=1e-10,
                  schedule_as="state", conserved={"water": PLANT_WATER}, diagonal_pivoting=True)
    class _water_and_sucrose(MechaHydraulics._plant_problem.equations):
        """
        The plant problem (its boundary sets, its root uptake and evaporation inherited) with the flows K (Δψ + σ Δπ)
        + the vapour path's, π = baseline − R T c on the liquid cells, and the steady sucrose on these flows: B q +
        (k V + O) c − s − b = 0 on the liquid nodes, c = 0 on the others; one Newton system, its Jacobian analytic
        (the flows' derivatives in ψ and, through π, in c; the weights' and the boundary exchange's in the flows).
        """

        _vapour = None                   # in the flows (coupled_flow)
        _osmotic_jacobian = None         # π is the sucrose's here

        @node_balance(field="psi")
        def _balance(self, psi, sucrose, conductance, xylem_axial_conductance, reflection_coefficient,
                     osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance, air_offset,
                     elongation_sink):
            B = self.graph_view.incidence
            F = coupled_flow(B, psi, sucrose, conductance + xylem_axial_conductance, reflection_coefficient,
                             osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance, air_offset)
            return np.asarray(B @ F).reshape(-1) + elongation_sink

        @node_balance(field="sucrose")
        def _sucrose(self, psi, sucrose, conductance, xylem_axial_conductance, reflection_coefficient,
                     osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance, air_offset,
                     diffusion_conductance, carried_fraction, upwind_edge, water_edge, boundary_concentration,
                     decay_rate, sucrose_source, solute_node):
            """The sucrose's balance (µmol d⁻¹)."""
            B = self.graph_view.incidence
            F = coupled_flow(B, psi, sucrose, conductance + xylem_axial_conductance, reflection_coefficient,
                             osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance, air_offset)
            balance = coupled_sucrose_balance(B, F, sucrose, diffusion_conductance, carried_fraction, upwind_edge,
                                              water_edge, boundary_concentration, decay_rate, sucrose_source)
            return SUCROSE_RESIDUAL_SCALE * np.where(solute_node > 0, balance, sucrose)

        sinks = boundary_set(where={"sucrose_sink": ">0"}, condition="dirichlet", value="sucrose_sink_value",
                             field="sucrose")
        unreached = boundary_set(where={"unreached_node": ">0"}, condition="dirichlet", value=0., field="sucrose")

        @graph_jacobian
        def _jacobian(self, psi, sucrose, conductance, xylem_axial_conductance, reflection_coefficient,
                      osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance, air_offset,
                      diffusion_conductance, carried_fraction, upwind_edge, water_edge, boundary_concentration,
                      decay_rate, solute_node):
            B = self.graph_view.incidence
            K = conductance + xylem_axial_conductance
            F = coupled_flow(B, psi, sucrose, K, reflection_coefficient, osmotic_baseline, osmotic_slope,
                             air_tail_conductance, air_head_conductance, air_offset)
            flow_psi, flow_sucrose = coupled_flow_derivatives(B, K, reflection_coefficient, osmotic_slope,
                                                              air_tail_conductance, air_head_conductance)
            in_psi, in_sucrose = coupled_sucrose_jacobian(B, F, sucrose, flow_psi, flow_sucrose, diffusion_conductance,
                                                          carried_fraction, upwind_edge, water_edge,
                                                          boundary_concentration, decay_rate)
            solute = solute_node > 0
            solute_rows = diags(solute.astype(float))
            return bmat([[B @ flow_psi, B @ flow_sucrose],
                         [SUCROSE_RESIDUAL_SCALE * solute_rows @ in_psi,
                          SUCROSE_RESIDUAL_SCALE * (solute_rows @ in_sucrose + diags((~solute).astype(float)))]],
                        format="csr")

        @graph_output("flow", location="edge")
        def _flow(self, psi, sucrose, conductance, xylem_axial_conductance, reflection_coefficient, osmotic_baseline,
                  osmotic_slope, air_tail_conductance, air_head_conductance, air_offset):
            return coupled_flow(self.graph_view.incidence, psi, sucrose, conductance + xylem_axial_conductance,
                                reflection_coefficient, osmotic_baseline, osmotic_slope, air_tail_conductance,
                                air_head_conductance, air_offset)

        @graph_output("water_potential", location="node")
        def _water_potential(self, psi, sucrose, osmotic_potential, sucrose_osmotic_potential, osmotic_slope,
                             vapour_node, leaf_temperature):
            """ψ + π, π the presets' with the coupled sucrose's −R T c (the vapour nodes' Kelvin equivalent)."""
            vapour, kelvin = self._liquid_equivalent(psi, vapour_node, leaf_temperature)
            pi = osmotic_potential - sucrose_osmotic_potential - osmotic_slope * sucrose
            return np.where(vapour, kelvin, psi + pi)

        @graph_output("tail_weight", location="edge")
        def _coupled_tail_weight(self, psi, sucrose, conductance, xylem_axial_conductance, reflection_coefficient,
                                 osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance,
                                 air_offset, diffusion_conductance, carried_fraction, upwind_edge):
            """The coupled flows' weights a, b (the sucrose's fluxes a c_tail − b c_head)."""
            F = coupled_flow(self.graph_view.incidence, psi, sucrose, conductance + xylem_axial_conductance,
                             reflection_coefficient, osmotic_baseline, osmotic_slope, air_tail_conductance,
                             air_head_conductance, air_offset)
            return edge_weights(diffusion_conductance, carried_fraction * F, upwind_edge > 0)[0]

        @graph_output("head_weight", location="edge")
        def _coupled_head_weight(self, psi, sucrose, conductance, xylem_axial_conductance, reflection_coefficient,
                                 osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance,
                                 air_offset, diffusion_conductance, carried_fraction, upwind_edge):
            F = coupled_flow(self.graph_view.incidence, psi, sucrose, conductance + xylem_axial_conductance,
                             reflection_coefficient, osmotic_baseline, osmotic_slope, air_tail_conductance,
                             air_head_conductance, air_offset)
            return edge_weights(diffusion_conductance, carried_fraction * F, upwind_edge > 0)[1]

        @graph_output("boundary_outflow", location="node")
        def _boundary_outflow(self, psi, sucrose, conductance, xylem_axial_conductance, reflection_coefficient,
                              osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance, air_offset,
                              water_edge, boundary_concentration):
            """The liquid boundary's exchange on the coupled flows: what each node gives it, and the solute its
            inflow brings (boundary_source)."""
            B = self.graph_view.incidence
            F = coupled_flow(B, psi, sucrose, conductance + xylem_axial_conductance, reflection_coefficient,
                             osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance, air_offset)
            return liquid_boundary_exchange(B, F, water_edge > 0, np.isfinite(boundary_concentration))[0]

        @graph_output("boundary_source", location="node")
        def _boundary_source(self, psi, sucrose, conductance, xylem_axial_conductance, reflection_coefficient,
                             osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance, air_offset,
                             water_edge, boundary_concentration):
            B = self.graph_view.incidence
            F = coupled_flow(B, psi, sucrose, conductance + xylem_axial_conductance, reflection_coefficient,
                             osmotic_baseline, osmotic_slope, air_tail_conductance, air_head_conductance, air_offset)
            inflow = liquid_boundary_exchange(B, F, water_edge > 0, np.isfinite(boundary_concentration))[1]
            return inflow * np.nan_to_num(boundary_concentration)
