#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
#       mecha.mecha_class
#
#       File author(s):
#           Dilhan Ozturk, Adrien Heymans, Jonas Sonnenschein
#
#       File contributor(s):
#           Tristan Gérault
#
#       File maintainer(s):
#           Valentin Couvreur
#
#       Copyright © by UCLouvain
#       Distributed under the LGPL License.
#       See accompanying file LICENSE.txt or copy at
#           https://www.gnu.org/licenses/lgpl-3.0.en.html
#
# -----------------------------------------------------------------------


from py_compile import main
import numpy as np 
from numpy import genfromtxt #Load data from a text file, with missing values handled as specified.
from numpy.random import *  # for random sampling
import scipy.linalg as slin #Linear algebra functions
from scipy.sparse.linalg import spsolve
import pylab #Found in the package pyqt
from pylab import *  # for plotting
import networkx as nx
import sys, os
import re
from pylab import *  # for plotting
import argparse # for command-line argument parsing


from openalea.mecha.legacy_reactions.utils.data_loader import *
from openalea.mecha.legacy_reactions.utils.network_builder import *
from openalea.mecha.legacy_reactions.utils.prepare_paraview import prepare_geometrical_properties
from openalea.mecha.legacy_reactions.utils.hydraulic_solver import HydraulicMatrixBuilder
from openalea.granap.network_base import AbstractNetwork
from openalea.mecha.legacy_reactions.utils.solute_transport import SoluteTransport

class Mecha:
    """Main class of the library, encodes a hydraulic anatomy to solve.
    """

    def __init__(self, all_input: Optional[InData] = None, network: Optional['NetworkBuilder'] = None):
        """Initialize the Mecha class.

        Parameters
        ----------
        all_input : InData, optional
            Input data containing all configurations.
        network : NetworkBuilder, optional
            Pre-populated NetworkBuilder (e.g. from GRANAP Organ).
        """
        if all_input is not None:
            self.all_input = all_input
        else:
            self.all_input = None

        if self.all_input is not None:
            self.boundary = self.all_input.boundary
            self.general = self.all_input.general
            self.geometry = self.all_input.geometry
            self.hormones = self.all_input.hormones
            self.hydraulic = self.all_input.hydraulic
            self.cellset_data = self.all_input.cellset_data
        else:
            self.boundary = None
            self.general = None
            self.geometry = None
            self.hormones = None
            self.hydraulic = None
            self.cellset_data = None

        self.results: List[Dict] = []
        self.standardized_results: List[np.ndarray] = []
        self.hydraulic_conductivities: Dict = {}

        if network is None:
            self.network = NetworkBuilder()
            if self.all_input is not None:
                self._build_anatomy()
        else:
            self.network = network
            if not network._is_populated:
                self.network.populate_from_network()
            self._initialize_from_network()

        if self.all_input is not None:
            self._count_surrounding_cells()
            self._set_hydraulics()

    
    @property
    def _details(self, verbose: bool = True):
        """Sums up the characteristics of the anatomy.

        Returns
        -------
        str
            A printable description of the anatomy.

        """

        description = "=== Mecha Configuration ===\n\n"

        if self.all_input is not None:
            description += self.all_input.info(verbose = False)

        if verbose:
            print(description)
        else:
            return description

    def _build_anatomy(self):
        """Build the anatomical network."""
        self.network.build_network(self.general, self.geometry, self.hormones, self.cellset_data)
        self.position=nx.get_node_attributes(self.network.graph,'position') #Updates nodes XY positions (micrometers)
        self.indice=nx.get_node_attributes(self.network.graph,'indice') #Node indices (walls, junctions and cells)
        self.geo_props = prepare_geometrical_properties(self.general, self.network, self.position, self.indice)
        if self.general.apo_contagion==2:
            self._initialize_apo_j_zombies0()
        
    def _initialize_from_network(self):
        """Initialize Mecha when using an external network (e.g. GRANAP Organ)."""
        self.position = nx.get_node_attributes(self.network.graph, 'position')
        self.indice = nx.get_node_attributes(self.network.graph, 'indice')
        self.geometry.intercellular_ids = self.network.cell_manager.intercellular
        self.geometry.passage_cell_ids = self.network.cell_manager.passage

        # prepare_geometrical_properties requires general
        if self.general is not None and self.hormones is not None:
            self.geo_props = prepare_geometrical_properties(
                self.general, self.network,
                self.position, self.indice
            )
        else:
            self.geo_props = None

    
    def _set_hydraulics(self) -> None:
        """Set up hydraulic properties and solution arrays."""
        # Initialize dimensions
        n_maturity = self.geometry.n_maturity
        n_scenarios = self.boundary.n_scenarios
        r_discret = self._get_r_discret()
        
        # phi tags
        phi_type = self.network.phi_type
        n_phi_layers = self.network.n_phi_layers
        self.network.cell_manager.tag_phi_thick_cells(phi_type, n_phi_layers)

        # Initialize solution arrays
        
        self._initialize_flow_arrays(n_maturity, n_scenarios) # Q_tot, kr_tot
        self._initialize_tropism_arrays(n_maturity, n_scenarios) # hydrotropism, hydropatterning
        self._initialize_osmotic_arrays(n_maturity, n_scenarios)# os, s, elong

        self._initialize_stf_arrays(r_discret, n_maturity, n_scenarios)
        self._initialize_layer_arrays(r_discret, n_maturity, n_scenarios)
        self._initialize_pressure_arrays(r_discret, n_maturity, n_scenarios)
        self.edge_flux_list = [[[] for _ in range(n_scenarios)] for _ in range(n_maturity)]

        # Set initial conditions for each maturity stage
        self._set_maturity_initial_conditions()
        

    def _get_r_discret(self) -> int:
        """Get the radial discretization value."""
        if self.network.r_discret[0] is not None:
            return int(self.network.r_discret[0])
        return 10  # Default value

    def _initialize_xylem_arrays(self, n_maturity: int, n_scenarios: int) -> None:
        """Initialize xylem-related arrays."""
        self.psi_xyl = np.empty((2,n_maturity, n_scenarios))
        self.psi_xyl[:] = np.nan

        self.dpsi_xyl = np.empty((n_maturity, n_scenarios))
        self.dpsi_xyl[:] = np.nan

        self.i_equil_xyl = np.nan  # Index of the equilibrium root xylem pressure scenario

        # Initialize with one extra row for total flow
        self.distributed_flow_xyl = np.empty((2, len(self.network.cell_manager.xylem) + 1, n_scenarios))
        self.distributed_flow_xyl[:] = np.nan
        
        for i in range(n_scenarios):
            self.psi_xyl[1,:, i] = self.boundary.scenarios[i].get("pressure_xyl_prox")
            self.psi_xyl[0,:, i] = self.boundary.scenarios[i].get("pressure_xyl_dist")
            self.dpsi_xyl[:, i] = self.boundary.scenarios[i].get("delta_p_xyl")

            # Set initial xylem flow rate if available
            if self.boundary.scenarios[i].get('flowrate_prox'):
                flowrate_prox = self.boundary.scenarios[i].get("flowrate_prox")
                flowrate_dist = self.boundary.scenarios[i].get("flowrate_dist")
                if flowrate_prox is not None:
                    self.distributed_flow_xyl[1, 0, i] = float(flowrate_prox)
                if flowrate_dist is not None:
                    self.distributed_flow_xyl[0, 0, i] = float(flowrate_dist)


    def _initialize_phloem_arrays(self, n_maturity: int, n_scenarios: int) -> None:
        """Initialize phloem-related arrays."""
        self.psi_sieve = np.empty((2,n_maturity, n_scenarios))
        self.psi_sieve[:] = np.nan

        self.dpsi_sieve = np.empty((n_maturity, n_scenarios))
        self.dpsi_sieve[:] = np.nan

        self.i_equil_sieve = np.nan  # Index of the equilibrium root phloem pressure scenario

        # Initialize with one extra row for total flow
        self.distributed_flow_sieve = np.empty((2, len(self.network.cell_manager.sieve) + 1, n_scenarios))
        self.distributed_flow_sieve[:] = np.nan

        for i_scenario in range(n_scenarios):
            self.psi_sieve[1, :, i_scenario] = self.boundary.scenarios[i_scenario].get("pressure_sieve_prox")
            self.psi_sieve[0, :, i_scenario] = self.boundary.scenarios[i_scenario].get("pressure_sieve_dist")
            self.dpsi_sieve[:, i_scenario] = self.boundary.scenarios[i_scenario].get("delta_p_sieve")

            # Set initial phloem flow rate if available
            if self.boundary.scenarios[i_scenario].get('flowrate_prox'):
                flowrate_prox = self.boundary.scenarios[i_scenario].get("flowrate_prox")
                flowrate_dist = self.boundary.scenarios[i_scenario].get("flowrate_dist")
                if flowrate_prox is not None:
                    self.distributed_flow_sieve[1, 0, i_scenario] = float(flowrate_prox)
                if flowrate_dist is not None:
                    self.distributed_flow_sieve[0, 0, i_scenario] = float(flowrate_dist)

    def _initialize_osmotic_arrays(self,n_maturity: int, n_scenarios: int) -> None:
        """Initialize osmotic-related arrays."""
        self.os_sieve = np.empty((n_maturity, n_scenarios))
        self.os_cortex = np.empty((n_maturity, n_scenarios))
        self.os_hetero = np.empty((n_maturity, n_scenarios))
        self.s_factor = np.empty((n_maturity, n_scenarios))
        self.s_hetero = np.empty((n_maturity, n_scenarios))
        self.elong_cell = np.empty((n_maturity, n_scenarios))
        self.elong_cell_side_diff = np.empty((n_maturity, n_scenarios))

    def _initialize_layer_arrays(self, r_discret: int, n_maturity: int, n_scenarios: int) -> None:
        """Initialize layer-based arrays."""
        self.uptake_layer_plus = np.zeros((r_discret, n_maturity, n_scenarios))
        self.uptake_layer_minus = np.zeros((r_discret, n_maturity, n_scenarios))
        self.flow_xyl_layer = np.zeros((r_discret, n_maturity, n_scenarios))
        self.flow_sieve_layer = np.zeros((r_discret, n_maturity, n_scenarios))
        self.flow_elong_layer = np.zeros((r_discret, n_maturity, n_scenarios))

    def _initialize_stf_arrays(self, r_discret: int, n_maturity: int, n_scenarios: int) -> None:
        """Initialize STF (Specific Tissue Function) arrays."""
        self.stf_mb = np.zeros((self.network.n_membrane, n_maturity, n_scenarios))
        self.stf_cell_plus = np.zeros((len(self.network.cell_manager), n_maturity, n_scenarios))
        self.stf_cell_minus = np.zeros((len(self.network.cell_manager), n_maturity, n_scenarios))
        self.stf_layer_plus = np.zeros((r_discret, n_maturity, n_scenarios))
        self.stf_layer_minus = np.zeros((r_discret, n_maturity, n_scenarios))

    def _initialize_pressure_arrays(self, r_discret: int, n_maturity: int, n_scenarios: int) -> None:
        """Initialize pressure and osmotic arrays."""
        self.psi_cell_layer = np.zeros((r_discret, n_maturity, n_scenarios))
        self.psi_wall_layer = np.zeros((r_discret, n_maturity, n_scenarios))
        self.os_cell_layer = np.zeros((r_discret, n_maturity, n_scenarios))
        self.n_os_cell_layer = np.zeros((r_discret, n_maturity, n_scenarios))
        self.os_wall_layer = np.zeros((r_discret, n_maturity, n_scenarios))
        self.n_os_wall_layer = np.zeros((r_discret, n_maturity, n_scenarios))
        self.n_wall_layer = np.zeros((r_discret, n_maturity, n_scenarios))

    def _initialize_flow_arrays(self, n_maturity: int, n_scenarios: int) -> None:
        """Initialize flow and conductivity arrays."""
        self.total_flow = np.zeros((n_maturity, n_scenarios))
        self.kr_tot = np.zeros((n_maturity, 1))

    def _initialize_tropism_arrays(self, n_maturity: int, n_scenarios: int) -> None:
        """Initialize tropism arrays."""
        self.hydropatterning = np.empty((n_maturity, n_scenarios))
        self.hydropatterning[:] = np.nan
        self.hydrotropism = np.empty((n_maturity, n_scenarios))
        self.hydrotropism[:] = np.nan

    def _initialize_apo_j_zombies0(self, use_thick: bool = True) -> None:
        """Initialize Apo_j_Zombies0 / Apo_j_cc arrays."""
        # if use_thick:
        #     for j in range(self.network.n_walls, self.network.n_wall_junction):
        #         j_idx = j - self.network.n_walls
        #         for cid in self.network.junction_to_wall[j_idx]:
        #             if np.isnan(cid):
        #                 continue
        #             cell_index = int(cid - self.network.n_wall_junction)
        #             if cell_index in self.hormones.apo_zombie0:
        #                 cc = self.hormones.apo_cc[self.hormones.apo_zombie0.index(cell_index)]
        #                 if j not in self.network.apo_zombies0:
        #                     self.network.apo_zombies0.append(j)
        #                     self.network.apo_cc.append(cc)
        pass

    def _set_maturity_initial_conditions(self) -> None:
        """Set initial conditions for each maturity stage."""

        n_scenarios = len(self.boundary.scenarios)
        n_maturity = len(self.geometry.maturity_stages)
        self._initialize_xylem_arrays(n_maturity, n_scenarios) # psi_xyl, dpsi_xyl, flow_xyl
        self._initialize_phloem_arrays(n_maturity, n_scenarios) # psi_sieve, dpsi_sieve, flow_sieve

        for i_maturity, maturity in enumerate(self.geometry.maturity_stages):

            barrier = int(maturity.get("barrier"))
            height = float(maturity.get("height"))
            self._set_hydraulic_conductivities(i_maturity, barrier, height)

            if self.boundary.scenarios[0].get('flow_xyl_prox') is not None:
                for i_scenario, _ in enumerate(self.boundary.scenarios):
                    self._handle_xylem_flow_conditions(i_maturity, i_scenario)
                    self._handle_phloem_flow_conditions(i_maturity, i_scenario)
            

    def _handle_xylem_flow_conditions(self, i_maturity: int, i_scenario: int) -> None:
        """Handle xylem flow conditions."""
        if np.isnan(self.distributed_flow_xyl[1, 0, i_scenario]):
            return

        if np.isnan(self.psi_xyl[1, i_maturity, i_scenario]) and np.isnan(self.dpsi_xyl[i_maturity, i_scenario]):
            self._distribute_xylem_flow()
            if self.distributed_flow_xyl[1, 0, i_scenario] == 0.0:
                self.i_equil_xyl = 0
        else:
            print('Error: Cannot have both pressure and flow BC at xylem boundary')

    def _distribute_xylem_flow(self) -> None:
        """Distribute xylem flow proportionally to xylem cross-section area."""
        flow = self.distributed_flow_xyl[1, 0, 0]
        for i in range(len(self.network.cell_manager.xylem)):
            self.distributed_flow_xyl[1, i+1, 0] = flow * self.network.xylem_area_ratio[i]

    def _handle_phloem_flow_conditions(self, i_maturity: int, i_scenario: int) -> None:
        """Handle phloem flow conditions."""
        if np.isnan(self.distributed_flow_sieve[1, 0, 0]):
            return

        if np.isnan(self.psi_sieve[1, i_maturity, i_scenario]) and np.isnan(self.dpsi_sieve[i_maturity, i_scenario]):
            self._distribute_phloem_flow()
            if self.distributed_flow_sieve[1, 0, 0] == 0.0:
                self.i_equil_sieve = 0
        else:
            print('Error: Cannot have both pressure and flow BC at phloem boundary')

    def _distribute_phloem_flow(self) -> None:
        """Distribute phloem flow proportionally to phloem cross-section area."""
        flow = self.distributed_flow_sieve[1, 0, 0]

        # Distribute flow
        for i in range(len(self.network.cell_manager.protosieve)):
            self.distributed_flow_sieve[1, i+1, 0] = flow * self.network.phloem_area_ratio[i]

    def _set_hydraulic_conductivities(self, i_maturity: int, barrier: int, height: float) -> None:
        """Set cell wall hydraulic conductivity and plasmodesmatal conductance."""
        hydraulic = self.hydraulic

        # Loop through hydraulic scenarios (default is 1)
        for h in range(hydraulic.n_hydraulics):
            # Cell wall hydraulic conductivity
            # Set wall conductivities based on barrier type
            kw_config = hydraulic.get_wall_conductivities(barrier, h)

            # Plasmodesmatal hydraulic conductance
            kpl_config = hydraulic.get_plasmodesmatal_conductance(h)

            # Contribution of aquaporins to membrane hydraulic conductivity
            kaqp_config = hydraulic.get_aquaporin_contributions(h)

            # Wall ↔ air-space (mesophyll) vapour coupling parameters
            kwa_config = self._get_wall_air_config(hydraulic, h)

            # Air-space ↔ air-space (mesophyll) vapour diffusion parameters
            k_air_config = self._get_air_link_config(hydraulic, h)

            # Calculate parameter a for cortex
            a_cortex, b_cortex = self._calculate_cortex_parameters(height = height, kaqp_cortex = kaqp_config['kaqp_cortex'], hydraulic = hydraulic)

            # Store values in a dictionary
            self._set_hydraulic_conductivities_dict(h, i_maturity, barrier, height, kw_config, kpl_config, kaqp_config, kwa_config, k_air_config, a_cortex, b_cortex)

    @staticmethod
    def _get_wall_air_config(hydraulic: HydraulicData, h: int) -> Dict[str, float]:
        """Assemble the wall ↔ air-space (Kelvin) coupling parameters.

        Values are read from :class:`HydraulicData` when available and fall
        back to physically sensible defaults otherwise, so the linearized
        vapour coupling in :meth:`HydraulicMatrixBuilder._fill_wall_air`
        always receives a complete parameter set.

        Parameters
        ----------
        hydraulic : HydraulicData
            Hydraulic configuration container.
        h : int
            Hydraulic-scenario index.

        Returns
        -------
        dict
            Keys: ``kwa`` (cm hPa⁻¹ d⁻¹), ``p_sat`` (saturation vapour
            pressure factor), ``psi_ref`` (linearization reference potential,
            hPa), ``M_w`` (water molar mass, g mol⁻¹), ``R`` (gas constant,
            hPa cm³ mol⁻¹ K⁻¹) and ``T`` (temperature, K).
        """
        getter = getattr(hydraulic, 'get_wall_air_conductances', None)
        if callable(getter):
            return getter(h)
        return {
            'kwa': float(getattr(hydraulic, 'kwa', 1.0E-04)),
            'p_sat': float(getattr(hydraulic, 'p_sat', 1.0)),
            'psi_ref': float(getattr(hydraulic, 'psi_ref_wall_air', 0.0)),
            'M_w': float(getattr(hydraulic, 'M_w', 18.015)),
            'R': float(getattr(hydraulic, 'R_gas', 8.314E4)),
            'T': float(getattr(hydraulic, 'T', 298.15)),
        }

    @staticmethod
    def _get_air_link_config(hydraulic: HydraulicData, h: int) -> Dict[str, float]:
        """Assemble the air-space ↔ air-space vapour diffusion parameters.

        Values are read from :class:`HydraulicData` when available and fall
        back to a physically sensible default otherwise.

        Parameters
        ----------
        hydraulic : HydraulicData
            Hydraulic configuration container.
        h : int
            Hydraulic-scenario index.

        Returns
        -------
        dict
            Key ``k_air`` (vapour diffusion conductivity, cm hPa⁻¹ d⁻¹).
        """
        getter = getattr(hydraulic, 'get_air_link_conductances', None)
        if callable(getter):
            return getter(h)
        return {
            'k_air': float(getattr(hydraulic, 'k_air', 1.0E-04)),
        }


    def _calculate_cortex_parameters(self, height: float, kaqp_cortex: float, hydraulic: HydraulicData) -> tuple:
        """Calculate parameter a for cortex."""
        if hydraulic.ratio_cortex == 1:  # Uniform AQP activity in all cortex membranes
            a_cortex = 0.0  # (1/hPa/d)
            b_cortex = kaqp_cortex  # (cm/hPa/d)
        else:
            # Calculate total surface and other parameters
            tot_surf_cortex = 0.0  # Total membrane exchange surface in cortical cells (square centimeters)
            temp = 0.0  # Term for summation (cm3)

            nwj = self.network.n_wall_junction
            has_cellset = hasattr(self.network, 'cellset') and self.network.cellset

            if has_cellset:
                # XML-path: iterate over cellset element tree
                for cell_group in self.network.cellset['cell_to_wall']:
                    cell_id = int(cell_group.getparent().get("id"))
                    for r in cell_group:
                        wall_id = int(r.get("id"))
                        if self.network.graph.nodes[nwj + cell_id]['cgroup'] == 4:  # Cortex
                            dist_cell = sqrt(
                                square(self.position[wall_id][0] - self.position[nwj + cell_id][0]) +
                                square(self.position[wall_id][1] - self.position[nwj + cell_id][1])
                            )
                            surf = (height + dist_cell) * self.network.wall_lengths[wall_id] * 1.0E-08
                            temp += surf * 1.0E-04 * (
                                self.network.distance_center_grav[wall_id] +
                                (hydraulic.ratio_cortex * self.network.distance_max_cortex -
                                 self.network.distance_min_cortex) / (1 - hydraulic.ratio_cortex)
                            )
                            tot_surf_cortex += surf
            else:
                # GRANAP-path: derive the same quantities from the graph
                for cell_id in range(len(self.network.cell_manager)):
                    node_id = nwj + cell_id
                    if self.network.graph.nodes[node_id].get('cgroup') != 4:  # Cortex only
                        continue
                    cell_pos = self.position[node_id]
                    for neighbor in self.network.graph.neighbors(node_id):
                        edge = self.network.graph.edges[node_id, neighbor]
                        if edge.get('path') == 'membrane' and neighbor < self.network.n_walls:
                            wall_pos = self.position[neighbor]
                            dist_cell = sqrt(
                                square(wall_pos[0] - cell_pos[0]) +
                                square(wall_pos[1] - cell_pos[1])
                            )
                            surf = (height + dist_cell) * self.network.wall_lengths[neighbor] * 1.0E-08
                            tot_surf_cortex += surf
                            temp += surf * 1.0E-04 * (
                                self.network.distance_center_grav[neighbor] +
                                (hydraulic.ratio_cortex * self.network.distance_max_cortex -
                                 self.network.distance_min_cortex) / (1 - hydraulic.ratio_cortex)
                            )

            if temp == 0.0:
                a_cortex = 0.0
                b_cortex = kaqp_cortex
            else:
                a_cortex = kaqp_cortex * tot_surf_cortex / temp  # (1/hPa/d)
                b_cortex = a_cortex * 1.0E-04 * (
                    hydraulic.ratio_cortex * self.network.distance_max_cortex -
                    self.network.distance_min_cortex
                ) / (1 - hydraulic.ratio_cortex)  # (cm/hPa/d)

        return a_cortex, b_cortex

    def _set_hydraulic_conductivities_dict(self, h: int, i_maturity: int, barrier: int, height: float, kw_config: np.ndarray, kpl_config: np.ndarray, kaqp_config: np.ndarray, kwa_config: Dict[str, float], k_air_config: Dict[str, float], a_cortex: float, b_cortex: float) -> None:
        """Set hydraulic conductivities in a dictionary."""
        self.hydraulic_conductivities[h, i_maturity, barrier] = {
            "kw": kw_config,
            "kpl": kpl_config,
            "kaqp": kaqp_config,
            "kwa": kwa_config,
            "k_air": k_air_config,
            "a_cortex": a_cortex,
            "b_cortex": b_cortex,
            "height": height,
        }



    def calculate_axial_conductance(self, i_maturity: int) -> tuple[np.ndarray, float]:
        """
        Calculates the axial conductances for a specific hydraulic scenario and maturity stage.
        
        Parameters:
        i_maturity: int, maturity stage index

        Returns:
        - K_axial: Array of axial conductances
        - K_xyl_spec: Specific axial conductance
        """

        hydraulic = self.hydraulic
        network = self.network

        barrier = self.geometry.maturity_stages[i_maturity].get('barrier')
        height = self.geometry.maturity_stages[i_maturity].get('height')


        #Axial conductances
        K_axial=np.zeros((len(network.cell_manager) + network.n_walls + network.n_junctions,1)) #Vector of apoplastic and plasmodesmatal axial conductances
        if barrier>0: 
            if hydraulic.axial_conductance_source==2:
                for K_xyl in hydraulic.k_xyl_elems:
                    cellnumber=int(K_xyl.get("id"))
                    K_axial[cellnumber+network.n_wall_junction]=float(K_xyl.get("value"))
                K_xyl_spec=sum(K_axial)*height/1.0E04
                for K_sieve in hydraulic.k_sieve_elems:
                    cellnumber=int(K_sieve.get("id"))
                    K_axial[cellnumber+network.n_wall_junction]=float(K_sieve.get("value"))
            else: #K_xyl_spec calculated from Poiseuille law (cm^3/hPa/d)
                for c in [c for c in network.cell_manager.xylem]:
                    # K_axial[c.node_id]=c.area**2/(8*3.141592*height*1.0E-05/3600/24)*1.0E-12 #(micron^4/micron)->(cm^3) & (1.0E-3 Pa.s)->(1.0E-05/3600/24 hPa.d)
                    K_axial[c.node_id]=c.area**2/(8*3.141592*height*1.3076E-05/3600/24)*1.0E-12 #(micron^4/micron)->(cm^3) & (1.3076E-3 Pa.s)->(1.3076E-05/3600/24 hPa.d) water at 10°C
                K_xyl_spec=sum(K_axial)*height/1.0E04
                # Update hydraulic.k_xyl for the scenario
                print(self.hydraulic.k_xyl)
                for c in [c for c in network.cell_manager.sieve]:
                    # K_axial[c.node_id]=c.area**2/(8*3.141592*height*1.0E-05/3600/24)*1.0E-12 #(micron^4/micron)->(cm^3) & (1.0E-3 Pa.s)->(1.0E-05/3600/24 hPa.d)
                    K_axial[c.node_id]=c.area**2/(8*3.141592*height*1.7E-05/3600/24)*1.0E-12 #(micron^4/micron)->(cm^3) & (1.7E-3 Pa.s)->(1.7E-05/3600/24 hPa.d) Phloem sap viscosity (Ross Eliott et al. 2017)
        else: # barrier=0
            if hydraulic.axial_conductance_source==2:
                for K_sieve in hydraulic.k_sieve_elems:
                    cellnumber=int(K_sieve.get("id"))
                    # network.protosieve_cells should have only unique id values
                    print(network.protosieve_cells)
                    if cellnumber+network.n_wall_junction in network.protosieve_cells:
                        K_axial[cellnumber+network.n_wall_junction]=float(K_sieve.get("value")[0])
            else: #Calculated from Poiseuille law (cm^3/hPa/d)
                for c in [c for c in network.cell_manager.protosieve]:
                    # K_axial[c.node_id]=c.area**2/(8*3.141592*height*1.0E-05/3600/24)*1.0E-12 #(micron^4/micron)->(cm^3) & (1.0E-3 Pa.s)->(1.0E-05/3600/24 hPa.d)
                    K_axial[c.node_id]=c.area**2/(8*3.141592*height*1.7E-05/3600/24)*1.0E-12 #(micron^4/micron)->(cm^3) & (1.7E-3 Pa.s)->(1.7E-05/3600/24 hPa.d) Phloem sap viscosity (Ross Eliott et al. 2017)

        return K_axial, K_xyl_spec

    def _count_surrounding_cells(self):
        """
        Count the number of surrounding cells of a given node.
        Uses geometry data when available, falls back to graph data from GRANAP.
        """
        n_walls = self.network.n_walls
        n_wall_junction = self.network.n_wall_junction

        # Get passage / intercellular cell IDs from geometry or graph
        passage_cell_ids = np.array([c.cell_id for c in self.network.cell_manager.passage])
        intercellular_ids = np.array([c.cell_id for c in self.network.cell_manager.intercellular])
        xylem_pieces = self.geometry.xylem_pieces

        # # When geometry exists but lists are empty, fall back to network-derived lists
        # # (happens when Mecha is built from a GRANAP network with a default InData)
        # if len(passage_cell_ids) == 0 and len(self.network.cell_manager.passage) > 0:
        #     passage_cell_ids = np.array([c.node_id for c in self.network.cell_manager.passage])
        # if len(intercellular_ids) == 0 and len(self.network.cell_manager.intercellular) > 0:
        #     intercellular_ids = np.array([c.node_id for c in self.network.cell_manager.intercellular])

        # Ensure we have self.list_ghostwalls
        if not hasattr(self, 'list_ghostwalls'):
            self.list_ghostwalls = []

        for node, edges in self.network.graph.adjacency():
            i = self.indice[node]
            count_endo, count_stele_overall, count_exo = 0, 0, 0
            count_epi, count_cortex, count_passage = 0, 0, 0
            count_xyl = 0
            count_interC = 0
            if i < n_walls:
                for neighboor, eattr in edges.items():
                    if eattr['path'] == 'membrane':
                        neighbor_cell_id = self.indice[neighboor] - n_wall_junction
                        if len(intercellular_ids) > 0 and any(intercellular_ids == neighbor_cell_id):
                            count_interC += 1
                            if count_interC == 2 and i not in self.list_ghostwalls:
                                self.list_ghostwalls.append(i)
                        elif self.network.graph.nodes[neighboor]['cgroup'] in [13, 19, 20]:
                            count_xyl += 1
                            if (count_xyl == 2 and xylem_pieces) and i not in self.list_ghostwalls:
                                self.list_ghostwalls.append(i)
                        elif len(passage_cell_ids) > 0 and any(passage_cell_ids == neighbor_cell_id):
                            count_passage += 1
                        elif self.network.graph.nodes[neighboor]['cgroup'] == 3:  # Endodermis
                            count_endo += 1
                        elif self.network.graph.nodes[neighboor]['cgroup'] > 4:  # Pericycle or stele
                            count_stele_overall += 1
                        elif self.network.graph.nodes[neighboor]['cgroup'] == 4:  # Cortex
                            count_cortex += 1
                        elif self.network.graph.nodes[neighboor]['cgroup'] == 1:  # Exodermis
                            count_exo += 1
                        elif self.network.graph.nodes[neighboor]['cgroup'] == 2:  # Epidermis
                            count_epi += 1
            # Store counts as node attributes
            self.network.graph.nodes[node]['count_endo'] = count_endo
            self.network.graph.nodes[node]['count_stele_overall'] = count_stele_overall
            self.network.graph.nodes[node]['count_exo'] = count_exo
            self.network.graph.nodes[node]['count_epi'] = count_epi
            self.network.graph.nodes[node]['count_cortex'] = count_cortex
            self.network.graph.nodes[node]['count_passage'] = count_passage
            self.network.graph.nodes[node]['count_xyl'] = count_xyl
            self.network.graph.nodes[node]['count_interC'] = count_interC
    
    def build_matrices(self, h, i_maturity):
        """
        Builds the Doussan matrix (matrix_W) and convection/diffusion matrices for a specific
        hydraulic scenario (h) and maturity stage using HydraulicMatrixBuilder.
        """
        builder = HydraulicMatrixBuilder(
            network=self.network, geometry=self.geometry,
            boundary=self.boundary,
            hydraulic=self.hydraulic, hormones=self.hormones,
            general=self.general, geo_props=self.geo_props,
            position=self.position, indice=self.indice
        )
        return builder.build(
            h=h, i_maturity=i_maturity,
            hydraulic_conductivities=self.hydraulic_conductivities,
            boundary=self.boundary,
            psi_xyl=self.psi_xyl, psi_sieve=self.psi_sieve,
            distributed_flow_xyl=self.distributed_flow_xyl,
            distributed_flow_sieve=self.distributed_flow_sieve
        )


    # ── Evaporating-wall (air-space) Dirichlet BC ─────────────────────────────
    def _collect_evaporating_wall_nodes(self) -> list:
        """Wall node ids on the wall ↔ air-space (``wall_air``) interfaces.

        Empty for anatomies without ``wall_air`` edges (e.g. roots), which keeps
        the air BC inert for the pre-existing root pathway.
        """
        g = self.network.graph
        cm = self.network.cell_manager
        nwj = self.network.n_wall_junction
        walls, seen = [], set()
        for u, v, eattr in g.edges(data=True):
            if eattr.get('path') != 'wall_air':
                continue
            wall = cm.get_wall_by_node_id(u) or cm.get_wall_by_node_id(v)
            wall_node = wall.node_id if wall is not None else (
                u if u < nwj else (v if v < nwj else None))
            if wall_node is not None and wall_node not in seen:
                seen.add(wall_node)
                walls.append(wall_node)
        return walls

    def set_air_wall_bc(self, psi_air: float, nodes: list = None) -> list:
        """Register a Dirichlet air/transpiration BC on the evaporating walls.

        Parameters
        ----------
        psi_air : float
            Liquid-equivalent water potential [hPa] imposed on the evaporating
            wall nodes (e.g. from a chosen potential or an RH via the Kelvin
            equation).
        nodes : list, optional
            Explicit wall node ids to pin.  Defaults to every wall on a
            ``wall_air`` edge (:meth:`_collect_evaporating_wall_nodes`).

        Returns
        -------
        list
            The wall node ids that will be pinned (empty ⇒ BC inert).
        """
        if nodes is None:
            nodes = self._collect_evaporating_wall_nodes()
        self._air_wall_bc = {'nodes': list(nodes), 'psi_air': float(psi_air)}
        self.distributed_flow_air = None   # Dirichlet and Neumann air BC are exclusive
        return list(nodes)

    def _apply_air_wall_bc(self, matrix_W, rhs):
        """Penalty-impose the registered air/transpiration BC before a solve.

        Pins each evaporating wall node to ``psi_air`` with a large-conductance
        penalty ``k_air`` (1e3× the largest physical diagonal).  Mutates
        ``matrix_W`` (LIL/CSR with item assignment) and ``rhs`` in place; a no-op
        when no BC is registered or no evaporating walls exist (root pathway).
        Stores ``k_air`` on the BC dict for the transpiration-flux read-back.
        """
        bc = getattr(self, '_air_wall_bc', None)
        if not bc or not bc['nodes']:
            return
        psi_air = bc['psi_air']
        diag = np.abs(matrix_W.diagonal())
        max_phys_diag = float(diag.max()) if diag.size else 1.0
        k_air = max(1e3 * max_phys_diag, 1.0)
        rhs_flat = np.asarray(rhs).ravel()
        for node in bc['nodes']:
            idx = self.indice[node]
            matrix_W[idx, idx] -= k_air
            rhs_flat[idx] -= k_air * psi_air
        rhs[:] = rhs_flat.reshape(rhs.shape)
        bc['k_air'] = k_air

    # ── Air-space Neumann BC (prescribed transpiration flux) ──────────────────
    def _collect_air_space_nodes(self) -> list:
        """Air-space cell node ids (mesophyll lacunae + sub-stomatal chambers)
        connected to the vapour network (``wall_air`` / ``air_link`` edges)."""
        g = self.network.graph
        nwj = self.network.n_wall_junction
        nodes = []
        for cid in range(self.network.n_cells):
            nd = nwj + cid
            if nd not in g or not self.network.is_wall_air_cell(nd):
                continue
            if any(e.get('path') in ('wall_air', 'air_link') for e in g[nd].values()):
                nodes.append(nd)
        return nodes

    def _distribute_transpiration_flow(self, flow_total: float,
                                       nodes: list = None) -> list:
        """Distribute an outward transpiration flux over the air spaces (Neumann BC).

        Needle counterpart of :meth:`_distribute_xylem_flow`: the total flux is
        split proportionally to the air-space cross-section areas and imposed as
        a nodal outflow on each air-space cell.  Replaces any Dirichlet air BC
        registered with :meth:`set_air_wall_bc`.

        Parameters
        ----------
        flow_total : float
            Total water flux [cm³/d] leaving the tissue through the air spaces
            (> 0 = transpiration), same units as ``distributed_flow_xyl``.
        nodes : list, optional
            Air-space cell node ids; defaults to :meth:`_collect_air_space_nodes`.

        Returns
        -------
        list
            The air-space node ids carrying the flux.
        """
        if nodes is None:
            nodes = self._collect_air_space_nodes()
        if not nodes:
            raise ValueError("No air-space cells found for the transpiration Neumann BC.")
        nwj = self.network.n_wall_junction
        areas = np.array([self.network.cell_areas[nd - nwj] for nd in nodes], dtype=float)
        self._air_wall_bc = None
        self.distributed_flow_air = {
            'nodes': list(nodes),
            'flows': float(flow_total) * areas / areas.sum(),   # cm³/d per node
            'total': float(flow_total),
        }
        return list(nodes)

    def _apply_air_flux_bc(self, rhs) -> None:
        """Add the registered air-space outflows to ``rhs`` (rhs_i = outflow at i)."""
        bc = getattr(self, 'distributed_flow_air', None)
        if not bc:
            return
        for node, q in zip(bc['nodes'], bc['flows']):
            rhs[self.indice[node]] += q


    @staticmethod
    def solve(matrix, rhs: np.ndarray, sparse_matrix: int) -> tuple:
        """Solve the system.

        Solve the system based on the provided configurations and network.
        """

        print("Solving system")
        t00 = time.perf_counter()  #Lasts about 35 sec in the 24mm root

        if sparse_matrix == 1 or hasattr(matrix, 'tocsr'):
            mat_csr = matrix.tocsr()
            rhs_1d = np.asarray(rhs).ravel()
            solution_1d = spsolve(mat_csr, rhs_1d)
            solution = solution_1d.reshape(-1, 1)
            verification_1 = np.allclose(mat_csr.dot(solution_1d), rhs_1d)
        else:
            solution = np.linalg.solve(matrix, rhs)  #Solving the equation to get potentials inside the network
            verification_1 = np.allclose(np.dot(matrix, solution), rhs)

        t01 = time.perf_counter()
        print(t01-t00, "seconds process time to solve system")
        return solution, verification_1

    def solve_all_W(self, h: int=0) -> tuple: 
        """Solve the hydraulic system for all maturity stages."""

        for i_maturity in range(self.geometry.n_maturity):
            self.solve_W(h = h, i_maturity = i_maturity)

    def compute_conductivities(self, h: int=0) -> tuple: 
        """Compute conductivities for all maturity stages."""

        self.root_hydraulic_properties = self.hydraulic.conductivities
        self.solve_all_W(h = h)
        idx = 0
        for i_maturity, maturity_stage in enumerate(self.geometry.maturity_stages):
            _, kx = self.calculate_axial_conductance(i_maturity = i_maturity)
            self.root_hydraulic_properties.append({'barrier': int(maturity_stage['barrier']), 
                            'height': float(maturity_stage['height']),
                            'kr': float(self.kr_tot[idx][0]),
                            'Kx': float(kx)})
            idx += 1 

    def elongation_BC(self, i_scenario: int, i_maturity: int) -> np.ndarray:
        """Calculate elongation boundary condition vector."""
        rhs_e = np.zeros((self.network.graph.number_of_nodes(), 1))
        
        # Unpack needed properties
        elong_cell = self.elong_cell[i_maturity][i_scenario]
        elong_side = self.elong_cell_side_diff[i_maturity][i_scenario]
        
        cm = self.network.cell_manager
        _, x_rel = self.network.get_relative_positions()
        
        barrier = int(self.geometry.maturity_stages[i_maturity].get("barrier"))

        if barrier == 0:  # No elongation from the Casparian strip on
            for wall_id in range(self.network.n_walls):
                th_p = cm.get_wall_by_node_id(wall_id).thickness
                w_l = cm.get_wall_by_node_id(wall_id).length
                rhs_e[wall_id][0] = w_l * th_p/2 * 1.0E-08 * \
                                    (elong_cell + (x_rel[wall_id][0] - 0.5) * elong_side) * \
                                    self.boundary.water_fraction_apo
            
            for cid in range(self.network.n_cells):
                node_idx = self.network.n_wall_junction + cid
                cell = cm.get_cell_by_id(cid)
                th_s = np.mean([w.thickness for w in cell.walls])
                if cell.area > cell.perimeter * th_s/2:
                    delta_grow = (cell.area - cell.perimeter * th_s/2) * 1.0E-8 * \
                                         (elong_cell + (x_rel[node_idx][0] - 0.5) * elong_side) * \
                                         self.boundary.water_fraction_sym
                    rhs_e[node_idx][0] = delta_grow
                else:
                    rhs_e[node_idx][0] = 0.0
                    
        return rhs_e
        
    def initialize_scenarios(self, i_scenario: int, i_maturity: int, Kmb: np.ndarray, verbose: bool=True, use_stored_psi_os: bool = False) -> tuple:
        """
        Initialize vectors and matrices for a specific scenario.
        
        Parameters
        ----------
        i_scenario : int
            Index of the scenario.
        i_maturity : int
            Index of the maturity stage.
        Kmb : np.ndarray
            Array of membrane conductances.
            
        Returns
        -------
        rhs : np.ndarray
            RHS vector.
        rhs_x : np.ndarray
            RHS vector for xylem.
        rhs_p : np.ndarray
            RHS vector for phloem.
        rhs_o : np.ndarray
            RHS vector for osmotic potential.
        """
        
        # Initialize vectors
        n_nodes = self.network.graph.number_of_nodes()
        rhs = np.zeros((n_nodes, 1))
        rhs_x = np.zeros((n_nodes, 1))
        rhs_p = np.zeros((n_nodes, 1))
        rhs_o = np.zeros((n_nodes, 1))
        
        # Scenario parameters
        s_hetero = int(self.boundary.scenarios[i_scenario].get("s_hetero"))
        s_factor = float(self.boundary.scenarios[i_scenario].get("s_factor"))
        self.s_hetero[i_maturity][i_scenario] = s_hetero
        self.s_factor[i_maturity][i_scenario] = s_factor
        
        # Elongation parameters
        self.elong_cell[i_maturity][i_scenario] = float(self.boundary.scenarios[i_scenario].get("elongation_midpoint_rate"))
        self.elong_cell_side_diff[i_maturity][i_scenario] = float(self.boundary.scenarios[i_maturity].get("elongation_side_rate_difference"))
        
        # Cell manager
        cm = self.network.cell_manager       
             
        # Reflection coefficients setup
        if s_hetero == 0:
            s_vals = {k: s_factor * 1.0 for k in ['epi', 'exo_epi', 'exo_cortex', 'cortex', 'endo_cortex', 
                                                 'endo_peri', 'peri', 'stele', 'comp', 'sieve',
                                                 'tf_parenchyma', 'tf_tracheid']}
        elif s_hetero == 1:
            s_vals = {k: s_factor * 1.0 for k in ['epi', 'exo_epi', 'exo_cortex', 'cortex', 'endo_cortex']}
            s_vals.update({k: s_factor * 0.5 for k in ['endo_peri', 'peri', 'stele', 'comp', 'sieve',
                                                       'tf_parenchyma', 'tf_tracheid']})
        elif s_hetero == 2:
            s_vals = {k: s_factor * 0.5 for k in ['epi', 'exo_epi', 'exo_cortex', 'cortex', 'endo_cortex']}
            s_vals.update({k: s_factor * 1.0 for k in ['endo_peri', 'peri', 'stele', 'comp', 'sieve',
                                                       'tf_parenchyma', 'tf_tracheid']})
            
        # Osmotic potentials setup
        os_hetero = int(self.boundary.scenarios[i_scenario].get("os_hetero"))
        os_cortex = float(self.boundary.scenarios[i_scenario].get("os_cortex"))
        os_sieve = float(self.boundary.scenarios[i_scenario].get("osmotic_sieve"))
        
        # Determine specific osmotic values based on os_hetero

        # self.boundary.get_osmotic_values()

        vals = {}
        if os_hetero == 0:
            base = os_cortex
            vals = {k: base for k in ['epi', 'exo', 'endo', 'peri', 'stele'] + [f'c{i}' for i in range(1,9)]}
            vals['comp'] = (os_sieve + os_cortex)/2
        elif os_hetero == 1:
            vals = {'epi': -5000, 'exo': -5700, 'endo': -6200, 'peri': -5000, 'stele': -7400}
            vals.update({f'c{i}': v for i, v in enumerate([-6400, -7100, -7800, -8500, -9000, -9300, -9000, -8500], 1)})
            vals['comp'] = (os_sieve - 7400)/2
        elif os_hetero == 2:
            vals = {'epi': -11200, 'exo': -11500, 'endo': -10500, 'peri': -9200, 'stele': -12100}
            vals.update({f'c{i}': v for i, v in enumerate([-11800, -12100, -12400, -12700, -12850, -12950, -12850, -12700], 1)})
            vals['comp'] = (os_sieve - 12100)/2
        elif os_hetero == 3:
            base = os_cortex
            vals = {k: base for k in ['epi', 'exo'] + [f'c{i}' for i in range(1,9)]}
            vals.update({'endo': (base - 5000.0)/2.0, 'peri': -5000.0, 'stele': -5000.0})
            vals['comp'] = (os_sieve - 5000.0)/2
        elif os_hetero == 4:
            os_epi = float(self.boundary.scenarios[i_scenario].get("osmotic_epi"))
            os_exo = float(self.boundary.scenarios[i_scenario].get("osmotic_exo"))
            os_endo = float(self.boundary.scenarios[i_scenario].get("osmotic_endo"))
            os_peri = float(self.boundary.scenarios[i_scenario].get("osmotic_peri"))
            os_stele = float(self.boundary.scenarios[i_scenario].get("osmotic_stele"))
            
            vals = {'epi': os_epi, 'exo': os_exo, 'endo': os_endo, 'peri': os_peri, 'stele': os_stele, 'cortex': os_cortex}
            vals.update({f'c{i}': os_cortex for i in range(1,9)})
            vals['comp'] = (os_sieve + os_stele)/2
        # Ensure all values are numeric (no NaNs)
        vals = {k: (float(v) if not np.isnan(v) else 0.0) for k, v in vals.items()}
        s_vals = {k: (float(v) if not np.isnan(v) else 0.0) for k, v in s_vals.items()}

        # print unique values
        if verbose:
            print(f"--- Debug Scenario: {i_scenario}, Maturity: {i_maturity} ---")
            print(f"os_cortex: {os_cortex}, os_sieve: {os_sieve}, s_factor: {s_factor}")
            print(f"Unique osmotic values: {set(vals.values())}")
            print(f"Unique sigma values: {set(s_vals.values())}")    
        
        if any(np.isnan(list(vals.values()))):
            print(f"WARNING: NaNs found in osmotic vals dictionary!")
        if any(np.isnan(list(s_vals.values()))):
            print(f"WARNING: NaNs found in sigma s_vals dictionary!")

        # Extract props
        r_rel, x_rel = self.network.get_relative_positions()
        L_diff = self.geo_props['L_diff']
        intercellular_ids = np.array([c.cell_id for c in cm.intercellular])
        
        # Calculate local soil/xyl osmotic potentials
        # Note: we calculate them during loop or pre-calculate? loop is easier for node dependence
        
        jmb = 0
        barrier = int(self.geometry.maturity_stages[i_maturity].get("barrier"))
        height=float(self.geometry.maturity_stages[i_maturity].get("height"))
        
        # Loop over network to fill Os_membranes and s_membranes and rhs_o
        # First calculate u (velocity) if c_flag
        u = np.zeros((2, 1))
        # Note: c_flag iterative optimization handles updating u and Os_membranes.
        # Here we just do the basic initialization/one-pass logic.
        
        scenario_data = self.boundary.scenarios[i_scenario]
        
        for node, edges in self.network.graph.adjacency():
            i = self.indice[node]
            if i < self.network.n_walls:
                # Calculate Os_soil_local and Os_xyl_local
                os_soil_local = 0.0
                os_xyl_local = 0.0
                
                r_val = float(r_rel[i][0]) if not np.isnan(r_rel[i][0]) else 0.0
                x_val = float(x_rel[i][0]) if not np.isnan(x_rel[i][0]) else 0.5
                
                if scenario_data['osmotic_symmetry_soil'] == 2:
                    if scenario_data['osmotic_diffusivity_soil'] == 0:
                        os_soil_local=float(scenario_data['osmotic_left_soil']+(scenario_data['osmotic_right_soil']-scenario_data['osmotic_left_soil'])*abs(r_val)**scenario_data['osmotic_shape_soil'])
                    else:
                        if r_val>=0:
                            os_soil_local=scenario_data['osmotic_left_soil']*np.exp(u[0][0]*abs(r_val)*L_diff[0]/scenario_data['osmotic_diffusivity_soil'])
                elif scenario_data['osmotic_symmetry_soil'] == 1:
                    os_soil_local=float(scenario_data['osmotic_left_soil']*(1-x_val)+scenario_data['osmotic_right_soil']*x_val)
                     
                if scenario_data['osmotic_symmetry_xyl'] == 2:
                     if scenario_data['osmotic_diffusivity_xyl'] == 0:
                         os_xyl_local=float(scenario_data['osmotic_endo']+(scenario_data['osmotic_xyl']-scenario_data['osmotic_endo'])*(1-abs(r_val))**scenario_data['osmotic_shape_xyl'])
                     else:
                         if r_val<0:
                             os_xyl_local=scenario_data['osmotic_xyl']*np.exp(-u[1][0]*abs(r_val)*L_diff[1]/scenario_data['osmotic_diffusivity_xyl'])
                elif scenario_data['osmotic_symmetry_xyl'] == 1:
                     os_xyl_local=float((scenario_data['osmotic_xyl']+scenario_data['osmotic_endo'])/2)

                # unpack count neighbors
                count_epi = self.network.graph.nodes[node]['count_epi']
                count_endo = self.network.graph.nodes[node]['count_endo']
                count_stele_overall = self.network.graph.nodes[node]['count_stele_overall']
                count_cortex = self.network.graph.nodes[node]['count_cortex']

                # Second loop for membrane connections
                for neighboor, eattr in edges.items():
                    j = self.indice[neighboor]
                    if j > i and eattr['path'] == "membrane":
                        rank_raw = self.network.cell_ranks[int(j - self.network.n_wall_junction)]
                        if not np.isnan(rank_raw):
                            rank = int(rank_raw)
                            row  = int(self.network.rank_to_row[rank]) \
                                   if rank in self.network.rank_to_row else 0
                        else:
                            rank = -1   # non-root tissue: fall through to cgroup checks
                            row  = 0
                        
                        # Determine os_membranes and s_membranes
                       
                        cell_os = 0.0
                        wall_os = os_soil_local
                        sig = 0.0
                        
                        cgroup = self.network.graph.nodes[neighboor]['cgroup']
                        
                        if rank == 1: # Exodermis
                            cell_os = vals['exo']
                            sig = s_vals['exo_epi'] if count_epi == 1 else s_vals['exo_cortex']
                            wall_os = os_soil_local
                        elif rank == 2: # Epidermis
                            cell_os = vals['epi']
                            sig = s_vals['epi']
                            wall_os = os_soil_local
                        elif rank == 3: # Endodermis
                            cell_os = vals['endo']
                            sig = s_vals['endo_cortex']
                            if count_stele_overall > 0 and count_endo > 0:
                                sig = s_vals['endo_peri']
                                wall_os = os_xyl_local if barrier > 0 else os_soil_local
                            elif count_stele_overall == 0 and count_cortex > 0:
                                wall_os = os_soil_local
                            else: # Between endodermal cells
                                wall_os = os_xyl_local if barrier > 0 else os_soil_local
                                sig = s_vals['endo_peri']
                        elif 40 <= rank < 50: # Cortex
                            if int(j - self.network.n_wall_junction) in intercellular_ids:
                                cell_os = os_soil_local
                                wall_os = os_soil_local
                                sig = 0
                            else:
                                c_key = f'c{max(1, min(8, 8 - (self.network.row_outer_cortex - row)))}'
                                cell_os = vals.get(c_key, vals.get('c1', 1))
                                sig = s_vals['cortex']
                                wall_os = os_soil_local
                        elif cgroup == 5: # Stele
                            cell_os = vals['stele']
                            sig = s_vals['stele']
                            wall_os = os_xyl_local if barrier > 0 else os_soil_local
                        elif rank == 16: # Pericycle
                            cell_os = vals['peri']
                            sig = s_vals['peri']
                            wall_os = os_xyl_local if barrier > 0 else os_soil_local
                        elif cgroup in [11, 23]: # Phloem
                            cell_os = os_sieve if not np.isnan(os_sieve) else vals['stele']
                            sig = s_vals['sieve']
                            wall_os = os_xyl_local if barrier > 0 else os_soil_local
                        elif cgroup in [12, 26]: # Companion
                            cell_os = vals['comp']
                            sig = s_vals['comp']
                            wall_os = os_xyl_local if barrier > 0 else os_soil_local
                        elif cgroup in [13, 19, 20]: # Xylem
                            if barrier == 0:
                                cell_os = vals['stele']
                                sig = s_vals['stele']
                                wall_os = os_soil_local
                            else:
                                cell_os = os_xyl_local
                                sig = 0.0
                                wall_os = os_xyl_local
                        elif cgroup == 17: # Transfusion parenchyma
                            cell_os = vals['stele']
                            sig = s_vals['tf_parenchyma']
                            wall_os = os_xyl_local if barrier > 0 else os_soil_local
                        elif cgroup == 18: # Transfusion tracheid
                            cell_os = vals['stele']
                            sig = s_vals['tf_tracheid']
                            wall_os = os_xyl_local if barrier > 0 else os_soil_local
                        
                        wall_obj = cm.get_wall_by_node_id(i)
                        cell_obj = cm.get_by_node_id(j)
                        mb = cm.get_membrane_by_edge(i, j)

                        if wall_obj is not None:
                            wall_obj.psi_os = wall_os
                        if cell_obj is not None and not use_stored_psi_os:
                            cell_obj.psi_os = cell_os
                        if mb is not None:
                            mb.sigma = sig
                        
                        K = Kmb[jmb][0]
                        if wall_obj is not None and cell_obj is not None and mb is not None:
                            rhs_o[i] += K * mb.sigma * (wall_obj.psi_os - cell_obj.psi_os)
                            rhs_o[j] += K * mb.sigma * (cell_obj.psi_os - wall_obj.psi_os)
                        
                        jmb += 1
        
         # print unique values
        if verbose:
            print(f"--- Debug Scenario: {i_scenario}, Maturity: {i_maturity} ---")
            print(f"os_soil: {os_soil_local}, os_xyl: {os_xyl_local}")

        # Calculate rhs_x (Xylem BC)
        if barrier > 0:
            psi_x = self.psi_xyl[1][i_maturity][i_scenario]
            flow_x = self.distributed_flow_xyl[1][0][i_scenario] if not np.isnan(self.distributed_flow_xyl[1][0][i_scenario]) else np.nan
            
            if not np.isnan(psi_x):
                for cid in [c.node_id for c in cm.xylem]:
                    if isinstance(self.hydraulic.k_xyl, list):
                        if len(self.hydraulic.k_xyl) == 1:
                            k_xyl_value = self.hydraulic.k_xyl[0]
                    else:
                        k_xyl_value = self.hydraulic.k_xyl
                    rhs_x[cid][0] = -k_xyl_value
            elif not np.isnan(flow_x):
                 for i, cid in enumerate([c.node_id for c in cm.xylem]):
                     rhs_x[cid][0] = self.distributed_flow_xyl[1][i+1][i_scenario]

        # Calculate rhs_p (Phloem BC)
        psi_p = self.psi_sieve[1][i_maturity][i_scenario]
        flow_p = self.distributed_flow_sieve[1][0][i_scenario] if not np.isnan(self.distributed_flow_sieve[1][0][i_scenario]) else np.nan
        
        target_sieve = [c.node_id for c in cm.protosieve] if barrier == 0 else [c.node_id for c in cm.sieve]
        k_sieve = self.hydraulic.k_sieve


        
        if not np.isnan(psi_p):
            for cid in target_sieve:
                rhs_p[cid][0] = -k_sieve[0]
                print("--- Debug target sieve:", cm.get_by_node_id(cid).cell_id, "with psi_p:", psi_p)
        elif not np.isnan(flow_p):
            for i, cid in enumerate(target_sieve):
                 rhs_p[cid][0] = self.distributed_flow_sieve[1][i+1][i_scenario]
                 print("--- Debug target sieve:", cm.get_by_node_id(cid).cell_id, "with flow_p:", flow_p)

        # Final NaN check for return vectors
        for name, vec in [("rhs", rhs), ("rhs_x", rhs_x), ("rhs_p", rhs_p), ("rhs_o", rhs_o)]:
            if np.any(np.isnan(vec)):
                print(f"CRITICAL: NaNs detected in {name} vector!")
                
        return rhs, rhs_x, rhs_p, rhs_o

    def water_flux(self, h: int=0, verbose:bool=True, use_stored_psi_os: bool = False) -> tuple:
        """
        Solve the hydraulic system for all maturity stages
        it then get the transmembrane fractions for the maturation stages
        
        it initializes the different boundary condition scenarios and solve the hydraulic
        system for each scenario.
            - osmotic potential
            - reflection coefficients
            - elongation BC
            - soil BC
            - pholem BC
            - xylem BC
        """

        for i_maturity in range(self.geometry.n_maturity):
            solution, _, matrix_W, Kmb, rhs_s = self.solve_W(h=h, i_maturity=i_maturity, use_stored_psi_os=use_stored_psi_os)
            # Calculate standard transmembrane fractions
            self.standard_transmembrane_fractions(solution, i_maturity, 0, Kmb)

            barrier = int(self.geometry.maturity_stages[i_maturity].get("barrier"))
            apo_barrier_type = self.geometry.maturity_stages[i_maturity].get("apo_barrier_type")
            if verbose: print(f"Solving for barrier={apo_barrier_type}")
            
            height_val = float(self.geometry.maturity_stages[i_maturity].get("height"))

            _, x_rel = self.network.get_relative_positions()

            for i_scenario in range(1,self.boundary.n_scenarios):
                rhs, rhs_x, rhs_p, rhs_o = self.initialize_scenarios(i_scenario, i_maturity, Kmb, use_stored_psi_os=use_stored_psi_os)
                 
                # Elongation BC
                if barrier==0:
                    rhs_e = self.elongation_BC(i_scenario, i_maturity)
                    rhs += rhs_e
                    
                # Adding up all BCs
                if verbose: print(f"Adding rhs_o for scenario {i_scenario}!")
            
                rhs += rhs_o

                # Persistent linearized wall-air (Kelvin) source term.  Added
                # to every scenario rhs since ``initialize_scenarios`` rebuilds
                # ``rhs`` from scratch; it must not be overwritten by BCs.
                rhs_wa = getattr(self, '_rhs_wall_air', None)
                if rhs_wa is not None:
                    rhs += rhs_wa

                # Evaporating-wall (air-space) Dirichlet BC — rhs contribution.
                # The matrix penalty is already included in ``matrix_W`` by
                # ``solve_W``; here add the matching ``-k_air·psi_air`` source
                # to each scenario's freshly-rebuilt rhs (needle only; inert when
                # no ``wall_air`` edges / no BC registered).
                air_bc = getattr(self, '_air_wall_bc', None)
                if air_bc and air_bc.get('nodes') and 'k_air' in air_bc:
                    k_air = air_bc['k_air']
                    psi_air = air_bc['psi_air']
                    for node in air_bc['nodes']:
                        rhs[self.indice[node]] -= k_air * psi_air
                self._apply_air_flux_bc(rhs)

                # Critical check for NaNs in rhs before soil BC
                if np.any(np.isnan(rhs)):
                    print(f"CRITICAL: NaNs detected in rhs for scenario {i_scenario}!")
                
                # Soil BC
                # x_rel is NaN for non-border nodes (no membrane neighbours),
                # but rhs_s is 0 there.  numpy evaluates 0*NaN=NaN, so we
                # must sanitise x_rel before the element-wise multiply.
                psi_soil_left  = self.boundary.scenarios[i_scenario].get('psi_soil_left', 0.0)
                psi_soil_right = self.boundary.scenarios[i_scenario].get('psi_soil_right', 0.0)
                x_rel_safe = np.nan_to_num(x_rel, nan=0.5)   # value irrelevant where rhs_s==0
                psi_soil_profile = psi_soil_left * (1 - x_rel_safe) + psi_soil_right * x_rel_safe
                if verbose: print(f"[soil BC] scen={i_scenario}: psi_soil_left={psi_soil_left}, psi_soil_right={psi_soil_right}, "
                      f"profile_range=[{np.nanmin(psi_soil_profile):.1f}, {np.nanmax(psi_soil_profile):.1f}]")
                rhs += np.multiply(rhs_s, psi_soil_profile)

                # Critical check for NaNs in rhs after soil BC
                if np.any(np.isnan(rhs)):
                    print(f"CRITICAL: NaNs detected in rhs for scenario {i_scenario}!")

                # Xylem BC
                psi_xyl_val = self.psi_xyl[1][i_maturity][i_scenario]
                flow_xyl_val = self.distributed_flow_xyl[1][0][i_scenario]

                if barrier > 0:
                    if not np.isnan(psi_xyl_val): # Pressure BC
                        for cid in [c.node_id for c in self.network.cell_manager.xylem]:
                            matrix_W[cid, cid] -= self.hydraulic.k_xyl
                        rhs += rhs_x * psi_xyl_val
                        if verbose: print(f"Adding xylem BC for scenario {i_scenario}")
                    elif not np.isnan(flow_xyl_val): # Flow BC
                        rhs += rhs_x
                        if verbose: print(f"Adding xylem BC for scenario {i_scenario}")

                # Critical check for NaNs in rhs after xylem BC
                if np.any(np.isnan(rhs)):
                    print(f"CRITICAL: NaNs detected in rhs for scenario {i_scenario}!")

                # Phloem BC
                psi_sieve_val = self.psi_sieve[1][i_maturity][i_scenario]
                flow_sieve_val = self.distributed_flow_sieve[1][0][i_scenario]

                if barrier == 0:
                    if not np.isnan(psi_sieve_val):
                         for cid in [c.node_id for c in self.network.cell_manager.protosieve]:
                             matrix_W[cid, cid] -= self.hydraulic.k_sieve
                         rhs += rhs_p * psi_sieve_val
                    elif not np.isnan(flow_sieve_val):
                         rhs += rhs_p
                elif barrier > 0:
                    if not np.isnan(psi_sieve_val):
                         for cid in [c.node_id for c in self.network.cell_manager.sieve]:
                             matrix_W[cid, cid] -= self.hydraulic.k_sieve
                         rhs += rhs_p * psi_sieve_val
                         if verbose: print(f"Adding phloem BC for scenario {i_scenario}!")
                    elif not np.isnan(flow_sieve_val):
                         rhs += rhs_p
                         if verbose: print(f"Adding phloem BC for scenario {i_scenario}!")

                # Critical check for NaNs in rhs after phloem BC
                if np.any(np.isnan(rhs)):
                    print(f"CRITICAL: NaNs detected in rhs for scenario {i_scenario}!")
                
                # Solve Doussan equation, results in soln matrix 
                solution, _ = self.solve(matrix=matrix_W, rhs=rhs, sparse_matrix=self.general.sparse_matrix)
                self.results.append({'maturity stage': i_maturity, 'scenario': i_scenario, 
                                     'solution': solution, 'matrix_W': matrix_W, 'Kmb': Kmb, 'rhs': rhs})

                # Removing Xylem and phloem BC terms
                self.remove_xyl_phloem_BC(matrix_W, i_maturity, i_scenario)

                # Calculate interface fluxes 
                q_soil, _, _ = self._calculate_interface_flows(i_maturity, solution, rhs, rhs_s, i_scenario)
                self.total_flow[i_maturity][i_scenario] = sum(q_soil)

                # Calcul of fluxes between nodes and creation of the edge_flux_list
                self.compute_edge_flows(solution, i_maturity, i_scenario)
                
                # Calculate standard transmembrane fractions for the scenario
                self.standard_transmembrane_fractions(solution, i_maturity, i_scenario, Kmb)
    

        if verbose: 
            print(f'--- {len(self.results)} solutions computed ---')
            # Printing total flow for each scenario and maturity stage 
            for i_scenario in range(self.boundary.n_scenarios):
                for i_maturity in range(self.geometry.n_maturity):
                    barrier_type = self.geometry.maturity_stages[i_maturity].get('apo_barrier_type')
                    print(f"Total flow for scenario {i_scenario} and maturity stage {barrier_type}: {self.total_flow[i_maturity][i_scenario]}")


    def standard_solute_flux(
        self,
        h: int = 0,
        i_maturity: int = 0,
        i_scenario: int = 0,
        diffusion_params: dict = None,
        capacitance_params: dict = None,
        mode: str = 'full',
        rhs: np.ndarray = None,
        boundary_conditions: dict = None,
        c_prev: np.ndarray = None,
        theta: float = 0.5,
        operators: str = 'T',
        scheme: str = 'upwind'
    ) -> np.ndarray:
        """Solve convection-diffusion for solute concentrations.

        Parameters
        ----------
        h : int
            Maturity-stage index for the HydraulicMatrixBuilder call.
        i_maturity : int
            Index into geometry.maturity_stages.
        i_scenario : int
            Index into edge_flux_list[i_maturity] (water-flow scenario).
        diffusion_params : dict, optional
            Keys: 'apo_wall', 'plasmodesmata', 'membrane' (all cm²/d), and
            optionally 'sigma' ({cgroup: σ}).  Defaults to zero diffusion.
        capacitance_params : dict, optional
            Keys: 'dt' (days), 'C_wall', 'C_cell'.  None → steady-state.
        mode : str
            'full' | 'apo' | 'sym'
        rhs : np.ndarray, optional
            Source/sink vector [mol/d per node]; zeros if omitted.
        boundary_conditions : dict, optional
            {node_index: concentration} Dirichlet constraints.
        c_prev : np.ndarray, optional
            Concentration at previous time step (dynamic mode).
        theta : float
            CN weighting: 0 = explicit Euler, 0.5 = Crank-Nicolson, 1.0 = implicit Euler.
        operators : str
            'T' (default) D+A full transport, 'D' diffusion only, 'A' advection only.
        scheme : str
            'upwind' (default) or 'sg' Scharfetter–Gummel exponentially-fitted flux.
                        SG couples D and A per edge and CANNOT be written as D + A_sg, so it
                        is only meaningful for operators='T': the whole operator is built in
                        one per-edge pass by build_transport_operator.  Requesting scheme='sg'
                        with operators='D' or 'A' raises ValueError.
        Returns
        -------
        np.ndarray
            Nodal concentrations of size n_matrix (depends on mode).
        """
        solver = SoluteTransport(self, diffusion_params or {}, capacitance_params, mode)
        if rhs is None:
            rhs = np.zeros(solver._matrix_size)
        return solver.solve(h, i_maturity, i_scenario, rhs,
                            boundary_conditions, c_prev, theta, operators, scheme)


    def solve_W(self, h: int=0, i_maturity: int=0, use_stored_psi_os: bool = False) -> tuple:
        """Solve the hydraulic system.

        Solve the hydraulic system based on the provided configurations and network.
        """
        # Unpack hydraulic properties for this scenario
        maturity_stages = self.geometry.maturity_stages
        barrier = int(maturity_stages[i_maturity].get("barrier"))
        height = float(maturity_stages[i_maturity].get("height"))

        # Build matrices (COO) and convert to CSR for in-place diagonal modifications
        # When use_stored_psi_os is True, preserve cell psi_os values set by
        # set_osmotic_from_concentration across the reset so initialize_scenarios
        # can read them for rhs_o instead of recomputing from the scenario dict.
        if use_stored_psi_os:
            saved_psi_os = {cell.cell_id: cell.psi_os
                            for cell in self.network.cell_manager}
        self.network.cell_manager.reset_hydraulic_properties()
        if use_stored_psi_os:
            for cell in self.network.cell_manager:
                cell.psi_os = saved_psi_os.get(cell.cell_id)
        matrix_W, matrix_C, rhs_C, rhs_p, rhs_x, rhs_s, rhs, rhs_wa, Kmb =\
            self.build_matrices(h = h, i_maturity = i_maturity)
        matrix_W = matrix_W.tocsr()
        # Add the persistent linearized wall-air (Kelvin) source term. It is
        # kept separate from the boundary-condition vectors and added here so
        # it is not overwritten by ``_apply_xylo_phloem_boundary``.
        rhs = rhs + rhs_wa
        # Cache for the per-scenario solves in ``water_flux`` where ``rhs`` is
        # re-initialised from scratch by ``initialize_scenarios``.
        self._rhs_wall_air = rhs_wa
        # Evaporating-wall (air-space) Dirichlet BC — inert unless registered via
        # ``set_air_wall_bc`` and the anatomy has ``wall_air`` edges (needle only).
        if getattr(self, '_air_wall_bc', None) and self._air_wall_bc['nodes']:
            matrix_W = matrix_W.tolil()
            self._apply_air_wall_bc(matrix_W, rhs)
            matrix_W = matrix_W.tocsr()
        self._apply_air_flux_bc(rhs)
        # Solve system
        solution, verification_1 = self.solve(matrix = matrix_W, rhs = rhs, sparse_matrix = self.general.sparse_matrix)

        # Store for visualization
        self.results.append({'maturity stage': i_maturity, 'solution': solution, 'matrix_W': matrix_W, 'Kmb': Kmb, 'rhs': rhs, 'scenario': 'standard water flow', 'h':h})

        # Calculate standard water flow
        if barrier==0:
            self.standard_water_flow(matrix_W, rhs_s, rhs_p, solution, height, i_maturity)
        else:
            self.standard_water_flow(matrix_W, rhs_s, rhs_x, solution, height, i_maturity)

        self.standardized_results.append(solution)
        self.compute_edge_flows(solution, i_maturity=i_maturity)
        return solution, verification_1, matrix_W, Kmb, rhs_s

    def compute_edge_flows(self, solution: np.ndarray, i_maturity: int = 0, i_scenario: Union[int, str] = 0) -> None:
        """Compute and store flow Q, cross-section area A, and velocity v on every graph edge.

        Reads the conductance ``K`` written by ``HydraulicMatrixBuilder`` onto
        each graph edge attribute during ``build_matrices()``, then computes:

        * ``Q``  (cm³ d⁻¹) — signed flow, positive from node *u* to node *v*.
        * ``A``  (cm²)     — cross-section area of the edge, path-dependent.
        * ``velocity`` (cm d⁻¹) — ``Q / A``.

        Also computes per-node quantities and stores them on graph nodes:
        * ``psi_p``, ``psi_os``, ``psi_total`` (hPa).
        * ``Q_in``, ``Q_out`` (cm³ d⁻¹).

        Values are also stored in ``self.edge_flux_list[i_maturity][i_scenario]``
        and back-propagated onto the HydraulicCell/Wall objects.
        """
        sol = np.asarray(solution).ravel()
        # Guard: replace NaN solution values with 0.0 to prevent propagation into Q
        if np.any(np.isnan(sol)):
            n_nan = int(np.sum(np.isnan(sol)))
            print(f"[compute_edge_flows] WARNING: {n_nan} NaN(s) in solution "
                  f"(mat={i_maturity}, scen={i_scenario}) — replacing with 0.0.")
            sol = np.nan_to_num(sol, nan=0.0)
        graph = self.network.graph
        cm = self.network.cell_manager

        # Retrieve geometry scalars needed for cross-section formulas.
        thickness = float(getattr(self.geometry, 'thickness', 1.0))  # µm
        height = 200.0
        if self.geometry.maturity_stages and i_maturity < len(self.geometry.maturity_stages):
            height = float(self.geometry.maturity_stages[i_maturity].get('height', 200.0))
            barrier = self.geometry.maturity_stages[i_maturity].get('barrier', 1)
        pd_section = float(getattr(self.geometry, 'pd_section', 7.47E-5))  # µm²

        # Initialise per-node accumulators
        Q_in  = {node_id: 0.0 for node_id in graph.nodes()}
        Q_out = {node_id: 0.0 for node_id in graph.nodes()}

        for u, v, eattr in graph.edges(data=True):
            K = eattr.get('K')
            if K is None:
                continue
            p_u = float(sol[self.indice[u]])
            p_v = float(sol[self.indice[v]])
            
            path = eattr.get('path', '')
            sigma = 1.0
            os_u = 0.0
            os_v = 0.0
            
            obj_u = cm.get_by_node_id(u) or cm.get_wall_by_node_id(u)
            obj_v = cm.get_by_node_id(v) or cm.get_wall_by_node_id(v)
            if obj_u is not None and obj_u.psi_os is not None:
                os_u = float(obj_u.psi_os) if not np.isnan(obj_u.psi_os) else 0.0
            if obj_v is not None and obj_v.psi_os is not None:
                os_v = float(obj_v.psi_os) if not np.isnan(obj_v.psi_os) else 0.0

            if path == 'membrane':
                mb = cm.get_membrane_by_edge(u, v)
                if mb is not None and mb.sigma is not None:
                    sigma = mb.sigma
            elif path == 'plasmodesmata':
                pd = cm.get_plasmodesmata_by_edge(u, v)
                if pd is not None and pd.sigma is not None:
                    sigma = pd.sigma
            else:
                sigma = 0.0 # for walls/junctions, no reflection

            if path == 'wall_air':
                # Linearized Kelvin coupling is asymmetric with a constant
                # offset: j = K_wall*psi_wall - K_air*x_air + offset, directed
                # from the wall node to the air-space node.  Resolve which of
                # (u, v) is the wall so the signed flux matches the u→v
                # convention used by the generic accumulator below.
                K_wall = float(eattr.get('K_wall', K))
                K_air = float(eattr.get('K_air', K))
                offset = float(eattr.get('offset', 0.0))
                wall_is_u = cm.get_wall_by_node_id(u) is not None
                if wall_is_u:
                    psi_wall, x_air = p_u, p_v
                    Q = K_wall * psi_wall - K_air * x_air + offset
                else:
                    psi_wall, x_air = p_v, p_u
                    # j flows wall→air (= v→u); negate for the u→v convention.
                    Q = -(K_wall * psi_wall - K_air * x_air + offset)
            else:
                Q = K * ((p_u - p_v) + sigma * (os_u - os_v))
            eattr['Q'] = Q
            eattr['sigma'] = sigma

            path = eattr.get('path', '')

            # ----------------------------------------------------------------
            # Cross-section area A (cm²) — path-dependent
            # ----------------------------------------------------------------
            A = 0.0
            if path == 'wall':
                # Cross section area of the cell wall
                A = (height * thickness) * 1.0e-8  # µm² → cm²

            elif path == 'membrane':
                    mb = cm.get_membrane_by_edge(u, v)
                    if mb is not None:
                        # suface area of the membrane against the cell wall
                        # height of section * length of the cell wall in contact with the membrane
                        A = (height * mb.length) * 1.0e-8  # µm² → cm²

            elif path == 'plasmodesmata':
                pd = cm.get_plasmodesmata_by_edge(u, v)
                
                is_xylem_interface = False
                if barrier > 0:
                    interface = (pd.cell_i.cgroup, pd.cell_j.cgroup)
                    if interface == (13,13):
                        is_xylem_interface = True
                
                if is_xylem_interface:
                    A = 0.0
                else:
                    A = float(pd.n_pd) * float(pd_section*pd.aperture_coef) * 1.0E-08 # µm² → cm²

            elif path == 'wall_air':
                # Exchange area already computed by _fill_wall_air (cm²);
                # reuse it directly for the velocity estimate.
                A = float(eattr.get('A', 0.0))

            elif path == 'air_link':
                # Exchange area already computed by _fill_air_link (cm²);
                # reuse it directly for the velocity estimate.
                A = float(eattr.get('A', 0.0))

            eattr['A'] = A
            vel = Q / A if A > 0.0 else 0.0
            eattr['velocity'] = vel

            # ----------------------------------------------------------------
            # Accumulate Q_in / Q_out for both endpoints
            # ----------------------------------------------------------------
            if Q >= 0.0:
                Q_in[u]  += Q
                Q_out[v] += Q
            else:
                Q_out[u] += -Q
                Q_in[v]  += -Q

            # ----------------------------------------------------------------
            # Back-propagate onto HydraulicCellManager objects
            # ----------------------------------------------------------------
            if path == 'wall':
                wall_obj = cm.get_wall_by_node_id(u) or cm.get_wall_by_node_id(v)
                if wall_obj is not None:
                    if wall_obj.kw is None:  # K is set once by build_matrices
                        wall_obj.kw = K
                    wall_obj.Q = Q           # always update Q per scenario
                    wall_obj.A = A
                    wall_obj.velocity = vel

            elif path == 'membrane':
                mb = cm.get_membrane_by_edge(u, v)
                if mb is not None:
                    mb.K_computed = K
                    mb.Q          = Q
                    mb.A          = A
                    mb.velocity   = vel

            elif path == 'plasmodesmata':
                pd = cm.get_plasmodesmata_by_edge(u, v)
                if pd is not None:
                    pd.K_computed = K
                    pd.Q   = Q
                    pd.A   = A
                    pd.velocity = vel
                    tf = eattr.get('temp_factor')
                    if tf is not None:
                        pd.temp_factor = tf

            elif path == 'wall_air':
                wa = cm.get_wall_air_by_edge(u, v)
                if wa is not None:
                    # K_computed / K_wall / K_air / offset are set once by
                    # build_matrices; only the per-scenario flow varies here.
                    wa.Q = Q
                    wa.A = A
                    wa.velocity = vel

            elif path == 'air_link':
                al = cm.get_air_link_by_edge(u, v)
                if al is not None:
                    # K_computed / k_air are set once by build_matrices;
                    # only the per-scenario flow varies here.
                    al.K_computed = K
                    al.Q = Q
                    al.A = A
                    al.velocity = vel

        # --------------------------------------------------------------------
        # Store per-node quantities on graph nodes and in cell_manager
        # --------------------------------------------------------------------
        for node_id in graph.nodes():
            sol_val = float(sol[self.indice[node_id]])
            obj = cm.get_by_node_id(node_id) or cm.get_wall_by_node_id(node_id)
            os_val = obj.psi_os if obj is not None and obj.psi_os is not None else 0.0
            
            graph.nodes[node_id]['psi_p']     = sol_val
            graph.nodes[node_id]['psi_os']    = os_val
            graph.nodes[node_id]['psi_total'] = sol_val + os_val
            graph.nodes[node_id]['Q_in']      = Q_in[node_id]
            graph.nodes[node_id]['Q_out']     = Q_out[node_id]

            # Back-propagate onto HydraulicCell or HydraulicWall objects
            cell_obj = cm.get_by_node_id(node_id)
            if cell_obj is not None:
                cell_obj.psi_p = sol_val
                cell_obj.psi_os = os_val
                cell_obj.psi_total  = sol_val + os_val
                cell_obj.Q_in  = Q_in[node_id]
                cell_obj.Q_out = Q_out[node_id]
            
            wall_obj = cm.get_wall_by_node_id(node_id)
            if wall_obj is not None:
                wall_obj.psi_p = sol_val
                wall_obj.psi_os = os_val
                wall_obj.psi_total  = sol_val + os_val
                wall_obj.Q_in  = Q_in[node_id]
                wall_obj.Q_out = Q_out[node_id]

        # --------------------------------------------------------------------
        # Store in edge_flux_list for results extraction
        # --------------------------------------------------------------------
        flux_records = []
        for u, v, eattr in graph.edges(data=True):
            if 'Q' in eattr:
                flux_records.append({'source': u, 'target': v, 'flux': eattr['Q']})

        if isinstance(i_scenario, int) and 0 <= i_scenario < len(self.edge_flux_list[i_maturity]):
            self.edge_flux_list[i_maturity][i_scenario] = flux_records

        # --------------------------------------------------------------------
        # Save a full state snapshot so the exporter can restore it without
        # re-running initialize_scenarios + compute_edge_flows.
        # --------------------------------------------------------------------
        snapshot = {
            'node_attrs': {
                nid: {
                    'psi_p':     graph.nodes[nid].get('psi_p'),
                    'psi_os':    graph.nodes[nid].get('psi_os'),
                    'psi_total': graph.nodes[nid].get('psi_total'),
                    'Q_in':      graph.nodes[nid].get('Q_in'),
                    'Q_out':     graph.nodes[nid].get('Q_out'),
                }
                for nid in graph.nodes()
            },
            'edge_attrs': {
                (u, v): {
                    'Q':        eattr.get('Q'),
                    'sigma':    eattr.get('sigma'),
                    'A':        eattr.get('A'),
                    'velocity': eattr.get('velocity'),
                }
                for u, v, eattr in graph.edges(data=True)
                if 'Q' in eattr
            },
            'wall_Q': {wall.node_id: wall.Q for wall in cm.walls},
            'membrane_Q': {
                (mb.wall.node_id, mb.cell.node_id): mb.Q for mb in cm.membranes
            },
            'cell_manager': cm,
        }

        # Store snapshot and edge_fluxes in the matching results entry
        for res in self.results:
            if res.get('maturity stage') == i_maturity:
                s = res.get('scenario')
                match = (s == i_scenario) or \
                        (i_scenario == 0 and s == 'standard water flow') or \
                        (s == 0 and i_scenario == 'standard water flow')
                if match:
                    res['state_snapshot'] = snapshot
                    res['edge_fluxes'] = flux_records
                    break

    def restore_scenario_state(self, i_maturity: int, i_scenario: Union[int, str] = 0) -> bool:
        """Restore graph node/edge attributes from a saved state snapshot.

        After ``compute_edge_flows`` runs for a scenario it saves a lightweight
        snapshot inside the matching ``self.results`` entry.  Calling this
        method re-applies that snapshot to the live graph so that export or
        plotting functions always see the correct per-scenario potentials and
        fluxes without having to re-solve the system.

        Parameters
        ----------
        i_maturity : int
            Maturity stage index.
        i_scenario : int or str
            Scenario key (int index, or ``'standard water flow'`` for scenario 0).

        Returns
        -------
        bool
            ``True`` if a snapshot was found and restored, ``False`` otherwise.
        """
        for res in self.results:
            if res.get('maturity stage') != i_maturity:
                continue
            s = res.get('scenario')
            match = (s == i_scenario) or \
                    (i_scenario == 0 and s == 'standard water flow') or \
                    (s == 0 and i_scenario == 'standard water flow')
            if not match:
                continue
            snap = res.get('state_snapshot')
            if snap is None:
                return False

            graph = self.network.graph
            self.network.cell_manager = snap['cell_manager']
            cm = self.network.cell_manager

            # Restore graph node attributes
            for nid, attrs in snap['node_attrs'].items():
                graph.nodes[nid].update({k: v for k, v in attrs.items() if v is not None})

            # Restore graph edge attributes
            for (u, v), attrs in snap['edge_attrs'].items():
                eattr = graph.edges.get((u, v), graph.edges.get((v, u)))
                if eattr is not None:
                    eattr.update({k: val for k, val in attrs.items() if val is not None})

            # Restore HydraulicWall Q values
            for wall in cm.walls:
                q = snap['wall_Q'].get(wall.node_id)
                if q is not None:
                    wall.Q = q

            # Restore HydraulicMembrane Q values
            for mb in cm.membranes:
                q = snap['membrane_Q'].get((mb.wall.node_id, mb.cell.node_id))
                if q is not None:
                    mb.Q = q

            return True
        return False

    def remove_xyl_phloem_BC(self, matrix_W, i_maturity: int, i_scenario: int = 0):

        barrier = int(self.geometry.maturity_stages[i_maturity].get("barrier"))
        #Removing xylem and phloem BC terms
        if barrier==0:
            if not np.isnan(self.psi_sieve[1][i_maturity][i_scenario]):
                for cid in [c.node_id for c in self.network.cell_manager.protosieve]:
                    matrix_W[cid, cid] += self.hydraulic.k_sieve
        else:
            if not np.isnan(self.psi_xyl[1][i_maturity][i_scenario]): #Pressure xylem BC
                for cid in [c.node_id for c in self.network.cell_manager.xylem]:
                    matrix_W[cid, cid] += self.hydraulic.k_xyl
            else:
                pass
        return matrix_W

    def _calculate_interface_flows(self, i_maturity: int, solution: np.ndarray, rhs: np.ndarray, rhs_s: np.ndarray, i_scenario: int = 0) -> tuple:
        """
        Calculate flow rates for soil, xylem or phloem interfaces.
        """
        q_xyl = []
        q_sieve = []
        q_soil=[]

        barrier = int(self.geometry.maturity_stages[i_maturity].get("barrier"))

        for ind in self.network.border_walls:
            q_soil.append(rhs_s[ind]*(solution[ind]-self.boundary.scenarios[i_scenario]['psi_soil_left'])) #(cm^3/d) Positive for water flowing into the root
        for ind in self.network.border_junction:
            q_soil.append(rhs_s[ind]*(solution[ind]-self.boundary.scenarios[i_scenario]['psi_soil_left'])) #(cm^3/d) Positive for water flowing into the root

        if barrier > 0:
            if not np.isnan(self.psi_xyl[1][i_maturity][i_scenario]):
                for cid in [c.node_id for c in self.network.cell_manager.xylem]:
                    Q = rhs[cid][0] * (solution[cid][0] - self.psi_xyl[1][i_maturity][i_scenario])
                    q_xyl.append(Q)
                    rank = int(self.network.cell_ranks[cid - self.network.n_wall_junction])
                    row = int(self.network.rank_to_row[rank])
                    self.flow_xyl_layer[row][i_maturity][i_scenario] += Q
            elif not np.isnan(self.distributed_flow_xyl[1][0][i_scenario]):
                 for cid in [c.node_id for c in self.network.cell_manager.xylem]:
                    Q = -rhs[cid][0]
                    q_xyl.append(Q)
                    rank = int(self.network.cell_ranks[cid - self.network.n_wall_junction])
                    row = int(self.network.rank_to_row[rank])
                    self.flow_xyl_layer[row][i_maturity][i_scenario] += Q
            else:
                 print("Error: Scenario >0 should have xylem pressure boundary conditions, or flow xylem should be defined")

        elif barrier == 0:
            if not np.isnan(self.psi_sieve[1][i_maturity][i_scenario]):
                for cid in [c.node_id for c in self.network.cell_manager.protosieve]:
                    Q = rhs[cid][0] * (solution[cid][0] - self.psi_sieve[1][i_maturity][i_scenario])
                    q_sieve.append(Q)
                    rank = int(self.network.cell_ranks[cid - self.network.n_wall_junction])
                    row = int(self.network.rank_to_row[rank])
                    self.flow_sieve_layer[row][i_maturity][i_scenario] += Q
            elif not np.isnan(self.distributed_flow_sieve[1][0][i_scenario]):
                for cid in [c.node_id for c in self.network.cell_manager.protosieve]:
                     Q = -rhs[cid][0]
                     q_sieve.append(Q)
                     rank = int(self.network.cell_ranks[cid - self.network.n_wall_junction])
                     row = int(self.network.rank_to_row[rank])
                     self.flow_sieve_layer[row][i_maturity][i_scenario] += Q
            else:
                print("Error: Scenario > 0 should have phloem pressure boundary conditions, or flow phloem should be defined")

        return q_soil, q_xyl, q_sieve


    # To be removed if new edge flux calculator is working
    def _calculate_edge_fluxes(self, i_maturity: int, i_scenario: int, matrix_W: np.ndarray, solution: np.ndarray) -> None:
        """Calculate fluxes between nodes and store in edge_flux_list."""
        
        fluxes = []
        # Iterate over non-zero elements of matrix_W
        # matrix_W[i, j] is -EquivConductance[i, j] for i != j
        
        # If matrix is sparse:
        if hasattr(matrix_W, "tocoo"):
             cx = matrix_W.tocoo()
             for i, j, v in zip(cx.row, cx.col, cx.data):
                 if i < j: # One way
                     k_e = -v 
                     if k_e > 0: 
                         f = k_e * (solution[i][0] - solution[j][0])
                         fluxes.append({'source': i, 'target': j, 'flux': f})
        else:
             # Dense matrix
             rows, cols = matrix_W.shape
             for i in range(rows):
                 for j in range(i+1, cols):
                     v = matrix_W[i, j]
                     if v != 0:
                         k_e = -v
                         if k_e > 0:
                             f = k_e * (solution[i][0] - solution[j][0])
                             fluxes.append({'source': i, 'target': j, 'flux': f})

        self.edge_flux_list[i_maturity][i_scenario] = fluxes

    def standard_water_flow(self, matrix_W: np.ndarray, rhs_s: np.ndarray, rhs: np.ndarray, solution: np.ndarray, height: float, i_maturity: int) -> None:
        """
        Calculate the flow rates at interfaces.

        rhs is iether for xylem or phloem
        xylem is triggered by barrier>0
        phloem is triggered by barrier==0
        """
        barrier = int(self.geometry.maturity_stages[i_maturity].get("barrier"))
        matrix_W = self.remove_xyl_phloem_BC(matrix_W, i_maturity)
        q_soil, q_xyl, q_sieve = self._calculate_interface_flows(i_maturity, solution, rhs, rhs_s)
            
        self.total_flow[i_maturity][0]=sum(q_soil) #Total flow rate at root surface
        if barrier>0:
            if not np.isnan(self.psi_xyl[1][i_maturity][0]):
                self.kr_tot[i_maturity][0]=self.total_flow[i_maturity][0]/(self.boundary.scenarios[0]['psi_soil_left']-self.psi_xyl[1][i_maturity][0])/self.network.perimeter/height/1.0E-04
            else:
                print('Error: Scenario 0 should have xylem pressure boundary conditions, except for the elongation zone')
        elif barrier==0:
            if not np.isnan(self.psi_sieve[1][i_maturity][0]):
                self.kr_tot[i_maturity][0]=self.total_flow[i_maturity][0]/(self.boundary.scenarios[0]['psi_soil_left']-self.psi_sieve[1][i_maturity][0])/self.network.perimeter/height/1.0E-04
            else:
                print('Error: Scenario 0 should have phloem pressure boundary conditions in the elongation zone')                

        if barrier>0 and np.isnan(self.psi_xyl[1][i_maturity][0]):
            self.psi_xyl[1][i_maturity][0]=0.0
            for cid in [c.node_id for c in self.network.cell_manager.xylem]:
                self.psi_xyl[1][i_maturity][0]+=solution[cid][0]/len(self.network.cell_manager.xylem) #Average of xylem water pressures
        elif barrier==0 and np.isnan(self.psi_sieve[1][i_maturity][0]):
            self.psi_sieve[1][i_maturity][0]=0.0
            for cid in [c.node_id for c in self.network.cell_manager.protosieve]:
                self.psi_sieve[1][i_maturity][0]+=solution[cid][0]/len(self.network.cell_manager.protosieve) #Average of protophloem water pressures

    #Calculation of standard transmembrane fractions
    def standard_transmembrane_fractions(self, solution, i_maturity, i_scenario, Kmb):
        """
        Calculates the standard transmembrane fractions for a given maturity stage.

        Parameters
        ----------
        i_maturity : int
            Maturity stage index.

        Returns
        -------
        None
        """

        #Calculation of standard transmembrane fractions
        jmb=0 #Index for membrane conductance vector
        passage_cell_ids = np.array(self.geometry.passage_cell_ids)
        barrier = int(self.geometry.maturity_stages[i_maturity].get("barrier"))
        
        # sol = np.asarray(solution).ravel()
            
        for node, edges in self.network.graph.adjacency() : #adjacency_iter returns an iterator of (node, adjacency dict) tuples for all nodes. This is the fastest way to look at every edge. For directed graphs, only outgoing adjacencies are included.
            i = self.indice[node] #Node ID number
            if i<self.network.n_walls: #wall ID 
                psi = solution[i][0]               
                for neighboor, eattr in edges.items(): #Loop on connections (edges)
                    j = self.indice[neighboor] #Neighbouring node ID number
                    path = eattr['path'] #eattr is the edge attribute (i.e. connection type)
                    if path == "membrane": #Membrane connection
                        psi_neigh = solution[j][0] #Neighbouring node water potential
                        K=Kmb[jmb][0]
                        jmb+=1
                        #Flow densities calculation
                        #Macroscopic distributed parameter for transmembrane flow
                        #Discretization based on cell layers and apoplasmic barriers
                        rank_raw = self.network.cell_ranks[j-self.network.n_wall_junction]
                        if np.isnan(rank_raw):
                            continue
                        rank = int(rank_raw)
                        if rank not in self.network.rank_to_row:
                            continue
                        row = int(self.network.rank_to_row[rank])
                        if rank == 1 and self.network.graph.nodes[node]['count_epi'] > 0: #Outer exodermis
                            row += 1
                        if rank == 3 and self.network.graph.nodes[node]['count_cortex'] > 0: #Outer endodermis
                            if any(passage_cell_ids==np.array(j-self.network.n_wall_junction)) and barrier==2:
                                row += 2
                            else:
                                row += 3
                        elif rank == 3 and self.network.graph.nodes[node]['count_stele_overall'] > 0: #Inner endodermis
                            if any(passage_cell_ids==np.array(j-self.network.n_wall_junction)) and barrier==2:
                                row += 1
                                
                        mb = self.network.cell_manager.get_membrane_by_edge(node, neighboor)
                        wall_obj = self.network.cell_manager.get_wall_by_node_id(node)
                        cell_obj = self.network.cell_manager.get_by_node_id(neighboor)
                        sigma = mb.sigma if mb is not None and mb.sigma is not None else 1.0
                        os_wall = wall_obj.psi_os if wall_obj is not None and wall_obj.psi_os is not None else 0.0
                        os_cell = cell_obj.psi_os if cell_obj is not None and cell_obj.psi_os is not None else 0.0
                        
                        flow = K * ((psi - psi_neigh) + sigma * (os_wall - os_cell))
                        if ((j-self.network.n_wall_junction not in self.geometry.intercellular_ids) and (j not in [c.node_id for c in self.network.cell_manager.xylem])) or barrier==0: #Not part of STF if crosses an intercellular space "membrane" or mature xylem "membrane" (that is no membrane though still labelled like one)
                            if flow > 0 :
                                self.uptake_layer_plus[row][i_maturity][i_scenario] += flow #grouping membrane flow rates in cell layers
                            else:
                                self.uptake_layer_minus[row][i_maturity][i_scenario] += flow
                            if flow/self.total_flow[i_maturity][i_scenario] > 0 :
                                self.stf_layer_plus[row][i_maturity][i_scenario] += flow/self.total_flow[i_maturity][i_scenario] #Cell standard transmembrane fraction (positive)
                                self.stf_cell_plus[j-self.network.n_wall_junction][i_maturity][i_scenario] += flow/self.total_flow[i_maturity][i_scenario] #Cell standard transmembrane fraction (positive)
                            else:
                                self.stf_layer_minus[row][i_maturity][i_scenario] += flow/self.total_flow[i_maturity][i_scenario] #Cell standard transmembrane fraction (negative)
                                self.stf_cell_minus[j-self.network.n_wall_junction][i_maturity][i_scenario] += flow/self.total_flow[i_maturity][i_scenario] #Cell standard transmembrane fraction (negative)
                            self.stf_mb[jmb-1][i_maturity][i_scenario] = flow/self.total_flow[i_maturity][i_scenario]

    

    def info(self) -> str:
        """Prints the descrition of the problem.

        Returns
        -------
        str
            Description of the problem.

        """
        return self._details
    

