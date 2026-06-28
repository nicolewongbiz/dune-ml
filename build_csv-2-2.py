#!/usr/bin/env python3
"""
CSV construction script — miniprod version. WITHOUT the full proximity cut. Proximity is now vertex-to-vertex — np.linalg.norm(vtx_i - vtx_j) on two 3-element arrays. The event_groups dict now stores a (3,) float array per interaction instead of a (N, 3) point cloud, so memory footprint per worker drops from potentially hundreds of MB to kilobytes. 

CHANGES:

New columns added from fields that were already on the truth object
-------------------------------------------------------------------
  1. vertex_x / vertex_y / vertex_z  — reco.vertex (3,) float array, split out
     so the notebook can reproduce the 3-panel spatial plots.
  2. true_vertex_x / true_vertex_y / true_vertex_z — truth.vertex (3,) float.
  3. current_type      — truth.current_type  (CC=0 / NC=1 integer)
  4. interaction_type  — truth.interaction_type
  5. interaction_id    — truth.interaction_id  (truth-side interaction index)
  6. true_id           — truth.id             (truth interaction object ID)
  7. true_pdg          — truth.pdg_code       (neutrino PDG, e.g. 12/14)
  8. target            — truth.target         (target atomic number Z)
 9. true_dedx         — compute_shower_dqdx(truth) if truth is not None.

Proximity cut (new, stored in CSV so notebook needs no HDF5 at runtime)
------------------------------------------------------------------------
 11. For every event, after all matched pairs are collected, compute pairwise
     minimum distances between every pair of reco interactions using their
     combined point clouds (same vstacking used for PCA). An interaction
     passes the proximity cut if its nearest-neighbour distance to any other
     interaction in the same event is >= PROXIMITY_DISTANCE_THRESHOLD (0.5 cm).
     Stored columns:
       min_proximity_distance — float, min distance to nearest other interaction
                                (NaN if this is the only interaction in the event)
       pass_proximity         — bool


NOTE:
----------------
Proximity is computed as vertex-to-vertex distance between reco interaction
vertices within the same event (NOT point-cloud pairwise distance).
Point-cloud proximity was the original approach but is far too slow at CSV-build
time: even with a 500-point subsample it allocates O(500²×3) float arrays for
every pair of interactions in every event across ~4000 files in parallel, which
saturates memory and CPU before a single file finishes.  Vertex-to-vertex is
O(n²) in the number of interactions per event and is a physically sensible proxy — two 
separate neutrino interactions whose vertices are within 0.5 cm are almost certainly the 
same interaction mis-reconstructed. If true point-cloud proximity is needed later it can 
be run as a post-processing step on the small surviving subset.
"""

import os
import sys
import yaml
import glob
import numpy as np
import pandas as pd
from multiprocessing import Pool
from tqdm import tqdm
from collections import defaultdict

sys.path.insert(0, '/sdf/data/neutrino/software/spine/src')
sys.path.insert(0, '/sdf/home/n/nicolew6/NuEEL-Selection')

from spine.driver import Driver
from data_process_modules import extract_particle_features, compute_shower_dqdx, pca_analysis

# ============================================================================
# Cut parameters
# ============================================================================
ANGLE_CUT_MAX             = 7.0      # degrees
DEDX_CUT_MIN              = -1.2     # MeV/cm
DEDX_CUT_MAX              = 2.5      # MeV/cm
ETHETA2_CUT_MAX           = 3.0      # MeV·rad²
KE_CUT_MIN                = 150.0    # MeV
RECO_TOPOLOGY_ALLOWED     = ['1e', '1g']

PCA_LONGITUDINAL_MIN      = -2
PCA_LONGITUDINAL_MAX      = 99960
PCA_TRANSVERSE_MAJOR_MIN  = 0.04
PCA_TRANSVERSE_MAJOR_MAX  = 9990.4
PCA_TRANSVERSE_MINOR_MIN  = 0.02
PCA_TRANSVERSE_MINOR_MAX  = 9990.2

PROXIMITY_DISTANCE_THRESHOLD = 0.5   # cm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_combined_points(interaction):
    """Vstack all particle point clouds for an interaction object (reco or truth)."""
    pts = []
    if interaction is None:
        return None
    if not hasattr(interaction, 'particles') or len(interaction.particles) == 0:
        return None
    for p in interaction.particles:
        if hasattr(p, 'points') and p.points is not None and len(p.points) > 0:
            pts.append(p.points)
    return np.vstack(pts) if pts else None


def _compute_proximity(interaction_records_in_event):
    """
    Vertex-to-vertex proximity within one event.
    interaction_records_in_event: list of (row_dict, reco_vertex_array_or_None)
    Fills min_proximity_distance and pass_proximity in each row_dict in place.
    O(n²) in interactions-per-event (typically ≤ ~10) with negligible allocation.
    """
    n = len(interaction_records_in_event)
    if n <= 1:
        for rec, _ in interaction_records_in_event:
            rec['min_proximity_distance'] = np.nan
            rec['pass_proximity'] = True
        return

    vertices = [vtx for _, vtx in interaction_records_in_event]

    for i, (rec, vtx_i) in enumerate(interaction_records_in_event):
        if vtx_i is None:
            rec['min_proximity_distance'] = np.nan
            rec['pass_proximity'] = False
            continue

        min_d = np.inf
        for j, vtx_j in enumerate(vertices):
            if j == i or vtx_j is None:
                continue
            d = float(np.linalg.norm(vtx_i - vtx_j))
            if d < min_d:
                min_d = d

        if np.isinf(min_d):
            rec['min_proximity_distance'] = np.nan
            rec['pass_proximity'] = True
        else:
            rec['min_proximity_distance'] = min_d
            rec['pass_proximity'] = (min_d >= PROXIMITY_DISTANCE_THRESHOLD)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def process_single_file(file_path):
    """
    Process one HDF5 file.  Returns a list of row dicts (one per reco↔truth
    matched pair).  Proximity columns are filled after all interactions in each
    event have been collected.
    """
    records = []

    cfg_template = f"""
base:
  verbosity: error
io:
  reader:
    file_keys: {file_path}
    name: hdf5
build:
  mode: both
  fragments: false
  particles: true
  interactions: true
  units: cm
"""
    try:
        driver = Driver(yaml.safe_load(cfg_template))

        # We need per-event grouping to compute proximity, so collect first,
        # then post-process.
        # Structure: event_key → list of (row_dict, combined_reco_points)
        event_groups = defaultdict(list)

        for data in driver:
            idx      = data.get('index', 0)
            event_id = data['run_info'].event if 'run_info' in data else 0

            for reco, truth in data.get('interaction_matches_r2t', []):

                # ── IDs ──────────────────────────────────────────────────────
                reco_id = reco.id if reco is not None else np.nan

                # ── Reco topology ─────────────────────────────────────────────
                reco_topology = reco.topology if reco is not None else ''

                # ── Fiducial ──────────────────────────────────────────────────
                is_fiducial_reco = bool(reco.is_fiducial) if reco is not None else False

                # ── Reco vertex xyz ───────────────────────────────────────────
                vertex_x = vertex_y = vertex_z = np.nan
                if reco is not None and hasattr(reco, 'vertex') and reco.vertex is not None:
                    vertex_x, vertex_y, vertex_z = (
                        float(reco.vertex[0]),
                        float(reco.vertex[1]),
                        float(reco.vertex[2]),
                    )

                # ── Reco particle features ────────────────────────────────────
                angle_wrt_beam       = np.nan
                reco_ke              = np.nan
                start_dedx           = np.nan
                vertex_distance_reco = np.nan
                reco_dedx            = np.nan
                longitudinal_reco    = np.nan
                transverse_major     = np.nan
                transverse_minor     = np.nan
                pc1_angle_reco       = np.nan

                if reco is not None and hasattr(reco, 'particles') and len(reco.particles) > 0:
                    # shower-level dE/dx
                    reco_dedx = compute_shower_dqdx(reco)

                    # PCA on ALL points combined
                    reco_combined_pts = _get_combined_points(reco)
                    if reco_combined_pts is not None:
                        pca_vars = pca_analysis(reco_combined_pts)

                        if isinstance(pca_vars, dict):
                            eigenvalues    = pca_vars['eigenvalues']
                            pc1_angle_reco = pca_vars['angle_wrt_beam']
                        else:
                            eigenvalues, eigenvectors, _ = pca_vars
                            th       = -0.101
                            beam_dir = np.array([0, np.sin(th), np.cos(th)])
                            pc1      = eigenvectors[:, 0]
                            cos_a    = np.clip(np.abs(np.dot(pc1, beam_dir)), -1.0, 1.0)
                            pc1_angle_reco = np.degrees(np.arccos(cos_a))

                        if eigenvalues[0] > 0:
                            longitudinal_reco = np.sqrt(eigenvalues[0])
                            transverse_major  = np.sqrt(eigenvalues[1]) / np.sqrt(eigenvalues[0])
                            transverse_minor  = np.sqrt(eigenvalues[2]) / np.sqrt(eigenvalues[0])

                    # Primary + valid particle: angle, KE, start_dedx, vertex_distance
                    primary_valid_particles = []
                    primary_valid_raw       = []
                    for particle in reco.particles:
                        info = extract_particle_features(particle)
                        if info.get('primary') and info.get('valid'):
                            primary_valid_particles.append(info)
                            primary_valid_raw.append(particle)

                    if primary_valid_particles:
                        pv          = primary_valid_particles[0]
                        raw_particle = primary_valid_raw[0]

                        reco_ke        = pv['reco_ke']
                        angle_wrt_beam = pv['angle_wrt_beam']
                        start_dedx     = pv['start_dedx']

                        if (hasattr(raw_particle, 'start_point')
                                and raw_particle.start_point is not None
                                and reco.vertex is not None):
                            vertex_distance_reco = float(
                                np.linalg.norm(raw_particle.start_point - reco.vertex)
                            )

                # ── Truth features ────────────────────────────────────────────
                true_ke               = np.nan
                true_angle_wrt_beam   = np.nan
                true_longitudinal     = np.nan
                true_transverse_major = np.nan
                true_transverse_minor = np.nan
                true_dedx             = np.nan

                true_vertex_x = true_vertex_y = true_vertex_z = np.nan

                if truth is None:
                    true_topology    = ''
                    true_energy      = np.nan
                    interaction_mode = np.nan
                    interaction_type = np.nan
                    interaction_id   = np.nan
                    true_id          = np.nan
                    true_pdg         = np.nan
                    current_type     = np.nan
                    target           = np.nan
                else:
                    true_topology    = truth.topology
                    true_energy      = truth.energy_init      # neutrino energy
                    interaction_mode = truth.interaction_mode
                    interaction_type = truth.interaction_type
                    interaction_id   = truth.interaction_id
                    true_id          = truth.id
                    true_pdg         = truth.pdg_code
                    current_type     = truth.current_type
                    target           = truth.target

                    if hasattr(truth, 'vertex') and truth.vertex is not None:
                        true_vertex_x = float(truth.vertex[0])
                        true_vertex_y = float(truth.vertex[1])
                        true_vertex_z = float(truth.vertex[2])

                    # shower-level dE/dx on truth side
                    true_dedx = compute_shower_dqdx(truth)

                    if hasattr(truth, 'particles') and len(truth.particles) > 0:
                        # true KE + angle of primary e/positron
                        for tp in truth.particles:
                            if getattr(tp, 'is_primary', False) and abs(tp.pdg_code) == 11:
                                true_ke = tp.ke
                                if hasattr(tp, 'start_dir') and tp.start_dir is not None:
                                    th       = -0.101
                                    beam_dir = np.array([0, np.sin(th), np.cos(th)])
                                    cos_a    = np.clip(
                                        np.abs(np.dot(tp.start_dir, beam_dir)), -1.0, 1.0
                                    )
                                    true_angle_wrt_beam = np.degrees(np.arccos(cos_a))
                                break

                        # truth PCA on all truth particle points combined
                        truth_combined_pts = _get_combined_points(truth)
                        if truth_combined_pts is not None:
                            truth_pca_vars = pca_analysis(truth_combined_pts)
                            if isinstance(truth_pca_vars, dict):
                                te = truth_pca_vars['eigenvalues']
                            else:
                                te, _, _ = truth_pca_vars
                            if te[0] > 0:
                                true_longitudinal      = np.sqrt(te[0])
                                true_transverse_major  = np.sqrt(te[1]) / np.sqrt(te[0])
                                true_transverse_minor  = np.sqrt(te[2]) / np.sqrt(te[0])

                # ── Eθ²  ──────────────────────────────────────────────────────
                if not (np.isnan(reco_ke) or np.isnan(angle_wrt_beam)):
                    e_theta2_reco = reco_ke * np.radians(angle_wrt_beam) ** 2
                else:
                    e_theta2_reco = np.nan

                # ── Cut flags ─────────────────────────────────────────────────
                pass_angle = (
                    not np.isnan(angle_wrt_beam) and angle_wrt_beam < ANGLE_CUT_MAX
                )
                pass_dedx = (
                    not np.isnan(start_dedx)
                    and DEDX_CUT_MIN < start_dedx < DEDX_CUT_MAX
                )
                pass_ke = (
                    not np.isnan(reco_ke) and reco_ke > KE_CUT_MIN
                )
                pass_etheta2 = (
                    not np.isnan(e_theta2_reco) and e_theta2_reco < ETHETA2_CUT_MAX
                )
                if not any(np.isnan(v) for v in [longitudinal_reco, transverse_major, transverse_minor]):
                    pass_pca = (
                        PCA_LONGITUDINAL_MIN     < longitudinal_reco < PCA_LONGITUDINAL_MAX
                        and PCA_TRANSVERSE_MAJOR_MIN < transverse_major  < PCA_TRANSVERSE_MAJOR_MAX
                        and PCA_TRANSVERSE_MINOR_MIN < transverse_minor  < PCA_TRANSVERSE_MINOR_MAX
                    )
                else:
                    pass_pca = False

                row = {
                    # IDs
                    'file_index':              file_path,
                    'index':                   idx,
                    'event_id':                event_id,
                    'reco_id':                 reco_id,
                    # Reco topology
                    'reco_topology':           reco_topology,
                    # Fiducial
                    'is_fiducial_reco':        is_fiducial_reco,
                    # Reco vertex xyz
                    'vertex_x':                vertex_x,
                    'vertex_y':                vertex_y,
                    'vertex_z':                vertex_z,
                    'vertex_distance_reco':    vertex_distance_reco,
                    # PCA features
                    'longitudinal_reco':       longitudinal_reco,
                    'transverse_major_reco':   transverse_major,
                    'transverse_minor_reco':   transverse_minor,
                    'pc1_angle_reco':          pc1_angle_reco,
                    # Particle-level reco features
                    'angle_wrt_beam':          angle_wrt_beam,
                    'reco_ke':                 reco_ke,
                    'reco_dedx':               reco_dedx,
                    'start_dedx':              start_dedx,
                    # Eθ²
                    'e_theta2_reco':           e_theta2_reco,
                    # Truth scalars
                    'true_energy':             true_energy,
                    'true_ke':                 true_ke,
                    'true_angle_wrt_beam':     true_angle_wrt_beam,
                    'true_dedx':               true_dedx,
                    'true_vertex_x':           true_vertex_x,
                    'true_vertex_y':           true_vertex_y,
                    'true_vertex_z':           true_vertex_z,
                    # Truth PCA
                    'true_longitudinal':       true_longitudinal,
                    'true_transverse_major':   true_transverse_major,
                    'true_transverse_minor':   true_transverse_minor,
                    # Truth interaction metadata
                    'true_topology':           true_topology,
                    'interaction_mode':        interaction_mode,
                    'interaction_type':        interaction_type,
                    'interaction_id':          interaction_id,
                    'true_id':                 true_id,
                    'true_pdg':                true_pdg,
                    'current_type':            current_type,
                    'target':                  target,
                    # Cut booleans (proximity filled below)
                    'pass_pca':                pass_pca,
                    'pass_angle':              pass_angle,
                    'pass_dedx':               pass_dedx,
                    'pass_ke':                 pass_ke,
                    'pass_etheta2':            pass_etheta2,
                    # Proximity placeholders — filled after per-event loop
                    'min_proximity_distance':  np.nan,
                    'pass_proximity':          True,
                }

                # Proximity key: reco vertex array
                reco_vtx_for_proximity = (
                    np.array([vertex_x, vertex_y, vertex_z])
                    if not np.isnan(vertex_x) else None
                )
                event_groups[event_id].append((row, reco_vtx_for_proximity))

        # ── Proximity pass — per event ────────────────────────────────────────
        for ev_id, group in event_groups.items():
            _compute_proximity(group)
            for row, _ in group:
                records.append(row)

    except Exception as exc:
        # Uncomment to debug: print(f"[WARN] {file_path}: {exc}", flush=True)
        pass

    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    input_pattern = '/sdf/data/neutrino/ndlar/spine/prod/miniprod_n5/*/*.hdf5'
    all_files = glob.glob(input_pattern)
    print(f"Found {len(all_files)} total files to process.")

    output_dir = './data_high_stats'
    os.makedirs(output_dir, exist_ok=True)

    num_workers = int(os.environ.get('SLURM_CPUS_PER_TASK', 16))
    print(f"Deploying parallel pool with {num_workers} workers...")

    master_records = []
    with Pool(processes=num_workers) as pool:
        results = list(tqdm(
            pool.imap_unordered(process_single_file, all_files, chunksize=4),
            total=len(all_files),
            desc="High-Stats Production Run",
        ))
        for sublist in results:
            master_records.extend(sublist)

    if master_records:
        df_master = pd.DataFrame(master_records)
        output_file = f'{output_dir}/high_stats_master_fixed.csv'
        df_master.to_csv(output_file, index=False)
        print(f"\nSuccessfully compiled {len(df_master):,} rows → {output_file}")
        print(f"Columns: {list(df_master.columns)}")
        print(df_master.dtypes)
    else:
        print("\nWarning: no records compiled.")

# for debugging: without parallel workers and only for 5 files
    def main():
#     input_pattern = '/sdf/data/neutrino/ndlar/spine/prod/miniprod_n5/*/*.hdf5'
#     all_files = glob.glob(input_pattern)
    
#     # 1. LIMIT TO FIRST 5 FILES
#     all_files = all_files[:5]
#     print(f"Found {len(all_files)} total files to process (DEBUG MODE).")

#     output_dir = './data_high_stats_final'
#     os.makedirs(output_dir, exist_ok=True)

#     master_records = []
    
#     # 2. RUN IN SERIAL (NO POOL)
#     # This loop runs one file at a time in the main thread
#     for file_path in tqdm(all_files, desc="Debugging Run"):
#         try:
#             sublist = process_single_file(file_path)
#             master_records.extend(sublist)
#         except Exception as e:
#             # 3. CRUCIAL: Print the actual error if a file fails
#             print(f"\nCRITICAL ERROR processing {file_path}")
#             print(f"Error details: {e}")
#             raise  # Re-raise the error to stop execution so you can read it

#     if master_records:
#         df_master = pd.DataFrame(master_records)
#         output_file = f'{output_dir}/high_stats_master_fixed.csv'
#         df_master.to_csv(output_file, index=False)
#         print(f"\nSuccessfully compiled {len(df_master):,} rows → {output_file}")
#     else:
#         print("\nWarning: no records compiled. Check if the files contained valid interaction data.")


if __name__ == '__main__':
    main()
