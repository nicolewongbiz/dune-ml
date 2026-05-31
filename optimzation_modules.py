"""
Optimization modules for cut parameter tuning using F1 score.
This module contains shared functions for applying cuts and calculating metrics.
"""

import numpy as np
from scipy.spatial import cKDTree
from spine.post.reco.geometry import GeoManager as Geometry


def apply_topology_cut(reco_topology, reco_particle_info, allowed_topologies=['1e', '1g']):
    """Apply topology cut."""
    indices_after_cut = []
    
    for i in range(len(reco_topology)):
        if reco_topology[i] in allowed_topologies:
            flag_non_em_particle_exist = False
            for j, info in enumerate(reco_particle_info[i]):
                if info['particle_pid'] > 100:  # not e or g
                    flag_non_em_particle_exist = True
                    break
            if not flag_non_em_particle_exist:
                indices_after_cut.append(i)
    
    return indices_after_cut


def apply_fiducial_cut(indices_prev_cut, reco_vertex, margin_module=1.5, margin_detector=5.0):
    """Apply fiducial volume cut using proper GeoManager Singleton patterns."""
    indices_after_cut = []
    
    # FIX 1 & 2: Clear old initialization state, call .initialize() with exact key 'ND-LAr', v3.2
    Geometry.reset()
    geo = Geometry.initialize('ND-LAr', version='3.2')
    
    # FIX 3: Store definition maps returned by the factory
    module_definition = geo.define_containment_volumes(margin=margin_module, mode='module')
    detector_definition = geo.define_containment_volumes(margin=margin_detector, mode='detector')
    
    cathode_x = [-300, -200, -100, 0, 100, 200, 300]
    
    for i in indices_prev_cut:
        # FIX 4: Pass definition configurations into positional check arguments
        if not geo.check_containment(module_definition, reco_vertex[i]):
            continue
        if not geo.check_containment(detector_definition, reco_vertex[i]):
            continue
        
        # Check if vertex x is too close to cathode surfaces
        vertex_x = reco_vertex[i][0]
        too_close_to_cathode = False
        for boundary_x in cathode_x:
            if abs(vertex_x - boundary_x) < margin_module:
                too_close_to_cathode = True
                break
        
        if not too_close_to_cathode:
            indices_after_cut.append(i)
    
    return indices_after_cut


def apply_angle_cut(indices_prev_cut, reco_particle_info, angle_max=7.0):
    """Apply angle cut on primary particles."""
    indices_after_cut = []
    
    for i in indices_prev_cut:
        pass_angle_cut = True
        for particle_info in reco_particle_info[i]:
            if not particle_info['primary'] or not particle_info['valid']:
                continue
            
            angle = particle_info['angle_wrt_beam']
            if angle > angle_max:
                pass_angle_cut = False
                break
        
        if pass_angle_cut:
            indices_after_cut.append(i)
    
    return indices_after_cut


def apply_dedx_cut(indices_prev_cut, reco_particle_info, dedx_min=-1.2, dedx_max=2.5):
    """Apply dE/dx cut."""
    indices_after_cut = []
    
    for i in indices_prev_cut:
        particle_list = reco_particle_info[i]
        num_primary_valid_particles = sum(1 for p in particle_list if p['primary'] and p['valid'])
        
        if num_primary_valid_particles == 0 or num_primary_valid_particles > 1:
            indices_after_cut.append(i)
            continue
        
        for particle_dict in particle_list:
            if particle_dict['primary'] and particle_dict['valid']:
                dedx = particle_dict['start_dedx']
                if dedx_min < dedx < dedx_max:
                    indices_after_cut.append(i)
                break
    
    return indices_after_cut


def apply_etheta2_cut(indices_prev_cut, reco_particle_info, etheta2_max=3.0):
    """Apply E*theta^2 cut."""
    indices_after_cut = []
    
    for i in indices_prev_cut:
        pass_etheta2_cut = True
        for particle_info in reco_particle_info[i]:
            if not particle_info['primary'] or not particle_info['valid']:
                continue
            
            ke = particle_info['reco_ke']
            angle_rad = np.radians(particle_info['angle_wrt_beam'])
            etheta2 = ke * angle_rad**2
            
            if etheta2 > etheta2_max:
                pass_etheta2_cut = False
                break
        
        if pass_etheta2_cut:
            indices_after_cut.append(i)
    
    return indices_after_cut


def apply_ke_cut(indices_prev_cut, reco_particle_info, ke_min=150.0):
    """Apply kinetic energy cut."""
    indices_after_cut = []
    
    for i in indices_prev_cut:
        pass_ke_cut = False
        for particle_info in reco_particle_info[i]:
            if not particle_info['primary'] or not particle_info['valid']:
                continue
            
            ke = particle_info['reco_ke']
            if ke > ke_min:
                pass_ke_cut = True
                break
        
        if pass_ke_cut:
            indices_after_cut.append(i)
    
    return indices_after_cut


def apply_pca_cut(indices_prev_cut, reco_pca_variables, 
                  pca_longitudinal_min=-2, pca_longitudinal_max=99960,
                  pca_transverse_major_min=0.04, pca_transverse_major_max=9990.4,
                  pca_transverse_minor_min=0.02, pca_transverse_minor_max=9990.2,
                  pca_pc1_angle_max=99999999999):
    """Apply PCA cuts."""
    indices_after_cut = []
    
    for i in indices_prev_cut:
        pca_vars = reco_pca_variables[i]
        
        if isinstance(pca_vars, dict):
            eigenvalues = pca_vars['eigenvalues']
            pc1_angle = pca_vars['angle_wrt_beam']
        else:
            eigenvalues, eigenvectors, centroid = pca_vars
            th = -0.101  # radians
            beam_direction = np.array([0, np.sin(th), np.cos(th)])
            pc1 = eigenvectors[:, 0]
            cos_angle = np.abs(np.dot(pc1, beam_direction))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            pc1_angle = np.arccos(cos_angle) * 180.0 / np.pi
        
        longitudinal_spread = np.sqrt(eigenvalues[0])
        transverse_major_spread = np.sqrt(eigenvalues[1]) / np.sqrt(eigenvalues[0])
        transverse_minor_spread = np.sqrt(eigenvalues[2]) / np.sqrt(eigenvalues[0])
        
        pass_all_cuts = True
        if not (pca_longitudinal_min < longitudinal_spread < pca_longitudinal_max):
            pass_all_cuts = False
        if not (pca_transverse_major_min < transverse_major_spread < pca_transverse_major_max):
            pass_all_cuts = False
        if not (pca_transverse_minor_min < transverse_minor_spread < pca_transverse_minor_max):
            pass_all_cuts = False
        if pca_pc1_angle_max < 90 and pc1_angle > pca_pc1_angle_max:
            pass_all_cuts = False
        
        if pass_all_cuts:
            indices_after_cut.append(i)
    
    return indices_after_cut


def apply_proximity_cut(indices_prev_cut, file_indices, event_ids, reco_ids, 
                        reco_particle_info, distance_threshold=0.5):
    """Apply proximity matrix checks using cached HDF5 point lookup files."""
    import yaml
    from spine.driver import Driver
    import pickle
    import os
    
    cache_dir = '/sdf/home/n/nicolew6/NuEEL-Selection'
    cache_file = os.path.join(cache_dir, 'proximity_cache.pkl')
    
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            proximity_cache = pickle.load(f)
    else:
        proximity_cache = {}
    
    cfg_template = '''
base:
  verbosity: info
build:
  mode: both
  fragments: false
  particles: true
  interactions: true
  units: cm
io:
  reader:
    file_keys: DATA_PATH
    name: hdf5
'''
    indices_pass_proximity = []
    
    for idx in indices_prev_cut:
        evt_id = event_ids[idx]
        reco_id = reco_ids[idx]
        cache_key = (evt_id, reco_id)
        
        if cache_key in proximity_cache:
            min_distance, closest_reco_id = proximity_cache[cache_key]
            if min_distance >= distance_threshold:
                indices_pass_proximity.append(idx)
            continue
        
        file_number = str(evt_id)[:4]
        file_path = f'/sdf/data/neutrino/ndlar/spine/prod/microprod_n4p1_v2/output_spine/MicroProdN4p1_NDComplex_FHC.flow2supera.full.000{file_number}.LARCV_spine.h5'
        
        cfg = cfg_template.replace('DATA_PATH', file_path)
        file_driver = Driver(yaml.safe_load(cfg))
        
        event_data = None
        for data in file_driver:
            if data['run_info'].event == evt_id:
                event_data = {}
                for reco, truth in data['interaction_matches_r2t']:
                    all_points = []
                    for particle in reco.particles:
                        if len(particle.points) > 0:
                            all_points.append(particle.points)
                    
                    if len(all_points) > 0:
                        event_data[reco.id] = np.vstack(all_points)
                    else:
                        event_data[reco.id] = np.array([]).reshape(0, 3)
                break

        if event_data is None or reco_id not in event_data:
            continue

        current_points = event_data[reco_id]
        current_tree = cKDTree(current_points)
        
        min_distance = float('inf')
        closest_reco_id = None
        
        for other_reco_id, other_points in event_data.items():
            if other_reco_id == reco_id or len(other_points) == 0:
                continue
            
            distances, _ = current_tree.query(other_points, k=1)
            min_dist_to_other = np.min(distances)
            
            if min_dist_to_other < min_distance:
                min_distance = min_dist_to_other
                closest_reco_id = other_reco_id
        
        proximity_cache[cache_key] = (min_distance, closest_reco_id)
        if min_distance >= distance_threshold:
            indices_pass_proximity.append(idx)
    
    with open(cache_file, 'wb') as f:
        pickle.dump(proximity_cache, f)
    
    return indices_pass_proximity


def apply_all_cuts(reco_topology, reco_vertex, reco_particle_info, reco_dedx_list, 
                   reco_pca_variables, params, enable_flags, 
                   file_indices=None, event_ids=None, reco_ids=None):
    """Apply all cuts sequentially based on parameters and enable flags."""
    total_events = len(reco_topology)
    
    if enable_flags.get('ENABLE_TOPOLOGY_CUT', True):
        indices = apply_topology_cut(reco_topology, reco_particle_info, 
                                     params.get('RECO_TOPOLOGY_ALLOWED', ['1e', '1g']))
    else:
        indices = list(range(len(reco_topology)))
    
    if enable_flags.get('ENABLE_FIDUCIAL_CUT', True):
        indices = apply_fiducial_cut(indices, reco_vertex, 
                                     params.get('MARGIN_MODULE', 1.5),
                                     params.get('MARGIN_DETECTOR', 5.0))
    
    if enable_flags.get('ENABLE_ANGLE_CUT', True):
        indices = apply_angle_cut(indices, reco_particle_info, 
                                  params.get('ANGLE_CUT_MAX', 7.0))
    
    if enable_flags.get('ENABLE_DEDX_CUT', True):
        indices = apply_dedx_cut(indices, reco_particle_info,
                                 params.get('DEDX_CUT_MIN', -1.2),
                                 params.get('DEDX_CUT_MAX', 2.5))
    
    if enable_flags.get('ENABLE_ETHETA2_CUT', True):
        indices = apply_etheta2_cut(indices, reco_particle_info,
                                    params.get('ETHETA2_CUT_MAX', 3.0))
    
    if enable_flags.get('ENABLE_KE_CUT', True):
        indices = apply_ke_cut(indices, reco_particle_info,
                               params.get('KE_CUT_MIN', 150.0))
    
    if enable_flags.get('ENABLE_PCA_CUT', False):
        indices = apply_pca_cut(indices, reco_pca_variables,
                                params.get('PCA_LONGITUDINAL_MIN', -2),
                                params.get('PCA_LONGITUDINAL_MAX', 99960),
                                params.get('PCA_TRANSVERSE_MAJOR_MIN', 0.04),
                                params.get('PCA_TRANSVERSE_MAJOR_MAX', 9990.4),
                                params.get('PCA_TRANSVERSE_MINOR_MIN', 0.02),
                                params.get('PCA_TRANSVERSE_MINOR_MAX', 9990.2),
                                params.get('PCA_PC1_ANGLE_MAX', 99999999999))
    
    if enable_flags.get('ENABLE_PROXIMITY_CUT', False):
        if file_indices is not None and event_ids is not None and reco_ids is not None:
            indices = apply_proximity_cut(indices, file_indices, event_ids, reco_ids,
                                          reco_particle_info,
                                          params.get('PROXIMITY_DISTANCE_THRESHOLD', 0.5))
    
    return indices


def calculate_efficiency_purity_f1(nuone_data, full_spill_data, params, enable_flags):
    """Calculate efficiency, purity, and F1 score for given cut parameters."""
    nuone_enable_flags = enable_flags.copy()
    nuone_enable_flags['ENABLE_PROXIMITY_CUT'] = False
    
    nuone_indices = apply_all_cuts(
        nuone_data['reco_topology'], nuone_data['reco_vertex'], nuone_data['reco_particle_info'],
        nuone_data['reco_dedx_list'], nuone_data['reco_pca_variables'], params, nuone_enable_flags,
        file_indices=nuone_data.get('file_index'), event_ids=nuone_data.get('event_id'), reco_ids=nuone_data.get('reco_id')
    )
    
    total_true_1e = sum(1 for t in nuone_data['true_topology'] if t == '1e')
    true_positive = sum(1 for i in nuone_indices if nuone_data['true_topology'][i] == '1e')
    efficiency = true_positive / total_true_1e if total_true_1e > 0 else 0
    
    full_spill_indices = apply_all_cuts(
        full_spill_data['reco_topology'], full_spill_data['reco_vertex'], full_spill_data['reco_particle_info'],
        full_spill_data['reco_dedx_list'], full_spill_data['reco_pca_variables'], params, enable_flags,
        file_indices=full_spill_data.get('file_index'), event_ids=full_spill_data.get('event_id'), reco_ids=full_spill_data.get('reco_id')
    )
    
    selected = len(full_spill_indices)
    true_1e_selected = sum(1 for i in full_spill_indices 
                          if full_spill_data['true_topology'][i] == '1e' 
                          and full_spill_data['interaction_mode'][i] == 7)
    
    background_count = selected - true_1e_selected
    signal_expectation = efficiency * 0.015 * 0.01 * 20483
    
    if background_count + signal_expectation > 0:
        purity = signal_expectation / (background_count + signal_expectation)
    else:
        purity = 0
        
    f1_score = 2 * (efficiency * purity) / (efficiency + purity) if (efficiency + purity) > 0 else 0
    return efficiency, purity, f1_score, (true_positive, total_true_1e), (true_1e_selected, selected)


# ADDED: Objective function definition for scipy optimizer - Nicole
def objective_function(x, nuone_data, full_spill_data, param_keys, base_params, enable_flags):
    """Objective function that maps optimization arrays back into metrics tracking.
    
    Returns negative F1 score since scipy minimizers look for a minimum point.
    """
    current_params = base_params.copy()
    for key, val in zip(param_keys, x):
        current_params[key] = val
        
    _, _, f1_score, _, _ = calculate_efficiency_purity_f1(nuone_data, full_spill_data, current_params, enable_flags)
    return -f1_score