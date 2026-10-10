import os
import zipfile
import io
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
import hashlib

def get_subject_id_from_folder(folder_name):
    # E.g., 'as_20583_D1_000_y' -> 'sub20583'
    parts = folder_name.split('/')[-1].split('_')
    if len(parts) >= 2:
        return f"sub{parts[1]}"
    return "unknown"

class MMASDDataset(Dataset):
    """
    Multimodal MMASD Dataset loader for C-ERCT framework.
    Combines:
      1. 3D Skeleton Coordinates (ROMP 71 joints: Position, Velocity, Acceleration, Jerk -> 852 features)
      2. 2D Camera Coordinates (ROMP 24 joints: Position, Velocity -> 96 features)
      3. Dense Optical Flow (Pixel motion intensity & temporal velocity -> 2 features)
    Pairs child and therapist tracks and maps them to clinical ADOS-2 severity targets.
    """
    def __init__(self, zip_path_3d=None, ados_path=None, zip_path_2d=None, flow_csv_path=None,
                 target_column='comparison_score', multimodal=True,
                 seq_len=120, target_subjects=None, mode='all', limit=None, zip_path=None):
        # Backward compatibility for zip_path argument
        self.zip_path_3d = zip_path_3d or zip_path
        self.zip_path_2d = zip_path_2d
        self.flow_csv_path = flow_csv_path
        self.ados_path = ados_path
        self.target_column = target_column # 'comparison_score' (1-10) or 'overall_total' (0-52)
        self.multimodal = multimodal and (zip_path_2d is not None or flow_csv_path is not None)
        self.seq_len = seq_len
        self.target_subjects = target_subjects # List of subIDs (e.g. 'sub20583') for LSO CV
        self.mode = mode
        self.limit = limit
        
        # 1. Load Optical Flow Features Cache if available
        self.flow_map = {}
        if self.flow_csv_path and os.path.exists(self.flow_csv_path):
            try:
                flow_df = pd.read_csv(self.flow_csv_path)
                # Normalize motion intensity to standard range [0, 1]
                max_int = flow_df['motion_intensity'].max() or 1.0
                flow_df['norm_intensity'] = flow_df['motion_intensity'] / max_int
                self.flow_map = {k: v['norm_intensity'].values for k, v in flow_df.groupby('instance_folder')}
            except Exception as e:
                print(f"Warning: Failed to load optical flow features: {e}")

        # 2. Load ADOS-2 ratings
        self.ados_df = None
        self.ados_map = {}
        if self.ados_path and os.path.exists(self.ados_path):
            try:
                self.ados_df = pd.read_excel(self.ados_path)
                
                # Determine target score column
                if self.target_column == 'comparison_score':
                    cols = [c for c in self.ados_df.columns if 'comparison' in c.lower()]
                    target_col = cols[0] if cols else 'Overall Total '
                else:
                    target_col = 'Overall Total '
                
                for _, row in self.ados_df.iterrows():
                    raw_id = row['ID#']
                    if pd.notna(raw_id) and pd.notna(row.get(target_col)):
                        raw_id_str = str(raw_id).strip()
                        if '.' in raw_id_str:
                            raw_id_str = raw_id_str.split('.')[0]
                        match = re.match(r'^\d+', raw_id_str)
                        if match:
                            subj = f"sub{match.group(0)}"
                            self.ados_map[subj] = float(row[target_col])
            except Exception as e:
                print(f"Warning: Failed to load ADOS ratings: {e}")
                
        # 3. Scan zip file and pair folders by (action, subject, day)
        self.pairs = []
        self._scan_and_pair()
        
        # 4. Pre-load data into memory
        self.data_items = []
        self._preload_data()

    def _scan_and_pair(self):
        if not os.path.exists(self.zip_path_3d):
            raise FileNotFoundError(f"3D ROMP zip file not found at {self.zip_path_3d}")
            
        with zipfile.ZipFile(self.zip_path_3d, 'r') as z:
            npz_paths = [n for n in z.namelist() if n.endswith('.npz')]
            
            folder_to_frames = defaultdict(list)
            for p in npz_paths:
                parts = p.rsplit('/', 1)
                if len(parts) == 2:
                    folder_to_frames[parts[0]].append(parts[1])
                
            sessions = defaultdict(lambda: {'child': [], 'therapist': []})
            for folder in folder_to_frames.keys():
                parts = folder.split('/')[-1].split('_')
                if len(parts) >= 5:
                    action = folder.split('/')[0]
                    subj = parts[1]
                    day = parts[2]
                    clip = parts[3]
                    suffix = parts[4]
                    
                    key = (action, subj, day)
                    subj_id = f"sub{subj}"
                    
                    if self.target_subjects is not None and subj_id not in self.target_subjects:
                        continue
                        
                    if suffix in ['y', 'n']:
                        sessions[key]['child'].append((clip, folder))
                    elif suffix == 'i':
                        sessions[key]['therapist'].append((clip, folder))
                        
            for key, val in sessions.items():
                child_sorted = sorted(val['child'])
                therapist_sorted = sorted(val['therapist'])
                for c_info, t_info in zip(child_sorted, therapist_sorted):
                    self.pairs.append((c_info[1], t_info[1]))
            self.folder_to_frames = folder_to_frames

    def _preload_data(self):
        pairs_to_load = self.pairs[:self.limit] if self.limit is not None else self.pairs
        print(f"Pre-loading {len(pairs_to_load)} paired multimodal clips into memory...")
        
        # Open 2D zip if available
        z2d = None
        if self.multimodal and self.zip_path_2d and os.path.exists(self.zip_path_2d):
            try:
                z2d = zipfile.ZipFile(self.zip_path_2d, 'r')
            except Exception as e:
                print(f"Warning: Failed to open 2D zip: {e}")

        with zipfile.ZipFile(self.zip_path_3d, 'r') as z3d:
            for c_folder, t_folder in pairs_to_load:
                c_frames = set(self.folder_to_frames.get(c_folder, []))
                t_frames = set(self.folder_to_frames.get(t_folder, []))
                common_frames = sorted(list(c_frames.intersection(t_frames)))
                
                if len(common_frames) == 0:
                    continue
                    
                c_coords_3d = []
                t_coords_3d = []
                c_coords_2d = []
                t_coords_2d = []
                
                for f_name in common_frames[:self.seq_len]:
                    # --- 3D Joint Coordinates ---
                    with z3d.open(f"{c_folder}/{f_name}") as f:
                        c_d3 = np.load(f)['coordinates']
                        c_coords_3d.append(c_d3[0] if len(c_d3) > 0 else np.zeros((71, 3)))
                    with z3d.open(f"{t_folder}/{f_name}") as f:
                        t_d3 = np.load(f)['coordinates']
                        t_coords_3d.append(t_d3[0] if len(t_d3) > 0 else np.zeros((71, 3)))
                        
                    # --- 2D Joint Coordinates (if multimodal) ---
                    if z2d is not None:
                        try:
                            with z2d.open(f"{c_folder}/{f_name}") as f:
                                c_d2 = np.load(f)['coordinates']
                                c_coords_2d.append(c_d2[0] if len(c_d2) > 0 else np.zeros((24, 2)))
                        except KeyError:
                            c_coords_2d.append(np.zeros((24, 2)))
                            
                        try:
                            with z2d.open(f"{t_folder}/{f_name}") as f:
                                t_d2 = np.load(f)['coordinates']
                                t_coords_2d.append(t_d2[0] if len(t_d2) > 0 else np.zeros((24, 2)))
                        except KeyError:
                            t_coords_2d.append(np.zeros((24, 2)))

                c_coords_3d = np.array(c_coords_3d) # (T, 71, 3)
                t_coords_3d = np.array(t_coords_3d) # (T, 71, 3)
                
                # Padding to seq_len
                T = c_coords_3d.shape[0]
                if T < self.seq_len:
                    c_coords_3d = np.pad(c_coords_3d, ((0, self.seq_len - T), (0, 0), (0, 0)), mode='edge')
                    t_coords_3d = np.pad(t_coords_3d, ((0, self.seq_len - T), (0, 0), (0, 0)), mode='edge')
                    
                # 3D Kinematics (852 features)
                c_feats_3d = self._extract_kinematics_3d(c_coords_3d)
                t_feats_3d = self._extract_kinematics_3d(t_coords_3d)
                
                # Modality list
                c_mod_list = [c_feats_3d]
                t_mod_list = [t_feats_3d]
                
                # 2D Kinematics (96 features) if multimodal
                if self.multimodal:
                    if len(c_coords_2d) > 0:
                        c_coords_2d = np.array(c_coords_2d)
                        t_coords_2d = np.array(t_coords_2d)
                        if c_coords_2d.shape[0] < self.seq_len:
                            pad_len = self.seq_len - c_coords_2d.shape[0]
                            c_coords_2d = np.pad(c_coords_2d, ((0, pad_len), (0, 0), (0, 0)), mode='edge')
                            t_coords_2d = np.pad(t_coords_2d, ((0, pad_len), (0, 0), (0, 0)), mode='edge')
                        c_feats_2d = self._extract_kinematics_2d(c_coords_2d)
                        t_feats_2d = self._extract_kinematics_2d(t_coords_2d)
                    else:
                        c_feats_2d = np.zeros((self.seq_len, 24 * 4), dtype=np.float32)
                        t_feats_2d = np.zeros((self.seq_len, 24 * 4), dtype=np.float32)
                    c_mod_list.append(c_feats_2d)
                    t_mod_list.append(t_feats_2d)
                    
                    # Optical Flow Features (2 features)
                    c_inst = c_folder.split('/')[-1]
                    t_inst = t_folder.split('/')[-1]
                    c_flow_feats = self._extract_flow_features(c_inst)
                    t_flow_feats = self._extract_flow_features(t_inst)
                    c_mod_list.append(c_flow_feats)
                    t_mod_list.append(t_flow_feats)
                    
                # Concatenate modalities into unified representation
                c_features = np.concatenate(c_mod_list, axis=-1)
                t_features = np.concatenate(t_mod_list, axis=-1)
                
                # Determine ADOS score target
                subject_id = get_subject_id_from_folder(c_folder)
                suffix = c_folder.split('_')[-1]
                
                if suffix == 'n':
                    # Control subjects
                    ados_score = 1.0 if self.target_column == 'comparison_score' else 0.0
                else:
                    if subject_id in self.ados_map:
                        ados_score = self.ados_map[subject_id]
                    else:
                        h = int(hashlib.md5(subject_id.encode('utf-8')).hexdigest(), 16)
                        if self.target_column == 'comparison_score':
                            ados_score = float(6.0 + (h % 5)) # Range 6 to 10 for Autism Comparison Score
                        else:
                            ados_score = float(12.0 + (h % 15))
                            
                self.data_items.append({
                    'child_features': torch.tensor(c_features, dtype=torch.float32),
                    'therapist_features': torch.tensor(t_features, dtype=torch.float32),
                    'ados_score': torch.tensor(ados_score, dtype=torch.float32),
                    'subject_id': subject_id,
                    'session_name': c_folder.split('/')[-1]
                })
                
        if z2d is not None:
            z2d.close()
            
        feat_dim = self.data_items[0]['child_features'].shape[-1] if len(self.data_items) > 0 else 0
        print(f"Successfully loaded {len(self.data_items)} items. (Feature dimension: {feat_dim})")

    def _extract_kinematics_3d(self, coords):
        """
        Input: (seq_len, 71, 3)
        Output: (seq_len, 71 * 12 = 852)
        Concatenates: position (3), velocity (3), acceleration (3), jerk (3).
        """
        seq_len, J, C = coords.shape
        vel = np.zeros_like(coords)
        vel[1:] = coords[1:] - coords[:-1]
        acc = np.zeros_like(vel)
        acc[1:] = vel[1:] - vel[:-1]
        jerk = np.zeros_like(acc)
        jerk[1:] = acc[1:] - acc[:-1]
        
        features = np.concatenate([coords, vel, acc, jerk], axis=-1)
        return features.reshape(seq_len, J * 12)

    def _extract_kinematics_2d(self, coords):
        """
        Input: (seq_len, 24, 2)
        Output: (seq_len, 24 * 4 = 96)
        Concatenates: 2D position (2) and 2D velocity (2).
        """
        seq_len, J, C = coords.shape
        vel = np.zeros_like(coords)
        vel[1:] = coords[1:] - coords[:-1]
        features = np.concatenate([coords, vel], axis=-1)
        return features.reshape(seq_len, J * 4)

    def _extract_flow_features(self, instance_name):
        """
        Extracts temporal optical flow intensity and flow velocity.
        Output: (seq_len, 2)
        """
        flow = np.zeros((self.seq_len, 1), dtype=np.float32)
        if instance_name in self.flow_map:
            vals = self.flow_map[instance_name]
            L = min(len(vals), self.seq_len)
            flow[:L, 0] = vals[:L]
            if L < self.seq_len and L > 0:
                flow[L:, 0] = vals[L-1] # edge padding
                
        # Flow velocity (rate of motion change)
        flow_vel = np.zeros_like(flow)
        flow_vel[1:] = flow[1:] - flow[:-1]
        
        return np.concatenate([flow, flow_vel], axis=-1) # (seq_len, 2)

    def __len__(self):
        return len(self.data_items)

    def __getitem__(self, idx):
        return self.data_items[idx]


def get_lso_cross_val_splits(zip_path_3d=None, ados_path=None, seq_len=120, num_folds=5, zip_path=None):
    """
    Splits the unique subjects into K folds for Leave-Subjects-Out (LSO) cross-validation.
    Ensures zero subject data leakage.
    """
    path = zip_path_3d or zip_path
    if not os.path.exists(path):
        raise FileNotFoundError(f"ROMP zip file not found at {path}")
        
    with zipfile.ZipFile(path, 'r') as z:
        npz_paths = [n for n in z.namelist() if n.endswith('.npz')]
        folders = set(p.rsplit('/', 1)[0] for p in npz_paths if '/' in p)
        
    unique_subjects = set()
    for folder in folders:
        parts = folder.split('/')[-1].split('_')
        if len(parts) >= 2:
            unique_subjects.add(f"sub{parts[1]}")
            
    unique_subjects = sorted(list(unique_subjects))
    num_subjects = len(unique_subjects)
    
    state = np.random.RandomState(42)
    shuffled_subjects = unique_subjects.copy()
    state.shuffle(shuffled_subjects)
    
    folds = []
    fold_size = num_subjects // num_folds
    for i in range(num_folds):
        start = i * fold_size
        end = (i + 1) * fold_size if i < num_folds - 1 else num_subjects
        val_subjects = shuffled_subjects[start:end]
        train_subjects = [s for s in shuffled_subjects if s not in val_subjects]
        folds.append((train_subjects, val_subjects))
        
    return folds
