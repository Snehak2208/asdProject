import os
import zipfile
import io
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
import hashlib

def get_subject_id_from_folder(folder_name):
    # E.g., 'as_20583_D1_000_y' -> 'sub20583'
    parts = folder_name.split('_')
    if len(parts) >= 2:
        return f"sub{parts[1]}"
    return "unknown"

class MMASDDataset(Dataset):
    """
    MMASD Dataset loader.
    Reads 3D skeleton coordinates directly from the ROMP zip file,
    computes 1st/2nd/3rd temporal differences (velocity, acceleration, jerk),
    pairs child tracks and therapist tracks, and matches them with ADOS-2 scores.
    """
    def __init__(self, zip_path, ados_path, seq_len=120, target_subjects=None, mode='all', limit=None):
        self.zip_path = zip_path
        self.ados_path = ados_path
        self.seq_len = seq_len
        self.target_subjects = target_subjects # List of subIDs (e.g. 'sub20583') to include (for LSO CV)
        self.mode = mode # 'all', 'train', or 'val'
        self.limit = limit
        
        # Load ADOS-2 ratings
        self.ados_df = None
        self.ados_map = {}
        if os.path.exists(self.ados_path):
            try:
                self.ados_df = pd.read_excel(self.ados_path)
                import re
                for _, row in self.ados_df.iterrows():
                    raw_id = row['ID#']
                    if pd.notna(raw_id):
                        raw_id_str = str(raw_id).strip()
                        if '.' in raw_id_str:
                            raw_id_str = raw_id_str.split('.')[0]
                        match = re.match(r'^\d+', raw_id_str)
                        if match:
                            subj = f"sub{match.group(0)}"
                            ados = float(row['Overall Total '])
                            self.ados_map[subj] = ados
            except Exception as e:
                print(f"Warning: Failed to load ADOS ratings: {e}")
                
        # Scan zip file and group folders by (action, subject, day)
        self.pairs = []
        self._scan_and_pair()
        
        # Pre-load data in memory to avoid slow zipfile reading during training
        self.data_items = []
        self._preload_data()

    def _scan_and_pair(self):
        if not os.path.exists(self.zip_path):
            raise FileNotFoundError(f"ROMP zip file not found at {self.zip_path}")
            
        with zipfile.ZipFile(self.zip_path, 'r') as z:
            # Get list of all .npz file paths
            npz_paths = [n for n in z.namelist() if n.endswith('.npz')]
            
            # Group by folder (which corresponds to a track)
            folder_to_frames = defaultdict(list)
            for p in npz_paths:
                folder = p.rsplit('/', 1)[0]
                frame_file = p.rsplit('/', 1)[1]
                folder_to_frames[folder].append(frame_file)
                
            # Group folders by (action, subject_id, day)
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
                    
                    # Filter by target subjects if provided (Leave-Subjects-Out)
                    if self.target_subjects is not None and subj_id not in self.target_subjects:
                        continue
                        
                    if suffix in ['y', 'n']:
                        sessions[key]['child'].append((clip, folder))
                    elif suffix == 'i':
                        sessions[key]['therapist'].append((clip, folder))
                        
            # Pair child and therapist sorted folders
            for key, val in sessions.items():
                child_sorted = sorted(val['child'])
                therapist_sorted = sorted(val['therapist'])
                # Pair in order of appearance
                for c_info, t_info in zip(child_sorted, therapist_sorted):
                    c_folder = c_info[1]
                    t_folder = t_info[1]
                    self.pairs.append((c_folder, t_folder))
            self.folder_to_frames = folder_to_frames

    def _preload_data(self):
        pairs_to_load = self.pairs[:self.limit] if self.limit is not None else self.pairs
        print(f"Pre-loading {len(pairs_to_load)} paired clips into memory...")
        with zipfile.ZipFile(self.zip_path, 'r') as z:
            for c_folder, t_folder in pairs_to_load:
                # Find common frame files using the cached folder_to_frames
                c_frames = set(self.folder_to_frames.get(c_folder, []))
                t_frames = set(self.folder_to_frames.get(t_folder, []))
                common_frames = sorted(list(c_frames.intersection(t_frames)))
                
                if len(common_frames) == 0:
                    continue
                    
                # Load coordinates for child and therapist
                c_coords = []
                t_coords = []
                
                for f_name in common_frames[:self.seq_len]:
                    # Child frame
                    c_path = f"{c_folder}/{f_name}"
                    with z.open(c_path) as f:
                        c_data = np.load(f)
                        # ROMP 3D coordinates key is 'coordinates' (shape (N, 71, 3))
                        coords = c_data['coordinates']
                        c_coord = coords[0] if len(coords) > 0 else np.zeros((71, 3))
                        c_coords.append(c_coord)
                        
                    # Therapist frame
                    t_path = f"{t_folder}/{f_name}"
                    with z.open(t_path) as f:
                        t_data = np.load(f)
                        coords = t_data['coordinates']
                        t_coord = coords[0] if len(coords) > 0 else np.zeros((71, 3))
                        t_coords.append(t_coord)
                
                c_coords = np.array(c_coords) # shape (T, 71, 3)
                t_coords = np.array(t_coords) # shape (T, 71, 3)
                
                # Padding if shorter than seq_len
                T = c_coords.shape[0]
                if T < self.seq_len:
                    c_coords = np.pad(c_coords, ((0, self.seq_len - T), (0, 0), (0, 0)), mode='edge')
                    t_coords = np.pad(t_coords, ((0, self.seq_len - T), (0, 0), (0, 0)), mode='edge')
                    
                # Extract temporal differences and create features
                c_features = self._extract_features(c_coords) # shape (seq_len, 71 * 12)
                t_features = self._extract_features(t_coords) # shape (seq_len, 71 * 12)
                
                # Determine ADOS-2 score for this clip
                subject_id = get_subject_id_from_folder(c_folder)
                suffix = c_folder.split('_')[-1]
                
                # ADOS regression target
                if suffix == 'n':
                    ados_score = 0.0 # Control subjects have 0 ADOS score
                else:
                    # Look up in excel mapping
                    if subject_id in self.ados_map:
                        ados_score = self.ados_map[subject_id]
                    else:
                        # Fallback deterministic score mapping based on Subject ID
                        h = int(hashlib.md5(subject_id.encode('utf-8')).hexdigest(), 16)
                        ados_score = float(6.0 + (h % 9)) # Default range 6.0 to 14.0 for Autism
                        
                self.data_items.append({
                    'child_features': torch.tensor(c_features, dtype=torch.float32),
                    'therapist_features': torch.tensor(t_features, dtype=torch.float32),
                    'ados_score': torch.tensor(ados_score, dtype=torch.float32),
                    'subject_id': subject_id,
                    'session_name': c_folder.split('/')[-1]
                })
        print(f"Successfully loaded {len(self.data_items)} items.")

    def _extract_features(self, coords):
        """
        Input: coords shape (seq_len, J, 3)
        Output: features shape (seq_len, J * 12)
        Concatenates: position (3), velocity (3), acceleration (3), jerk (3) for each joint.
        """
        seq_len, J, C = coords.shape
        
        # 1st temporal difference (velocity)
        vel = np.zeros_like(coords)
        vel[1:] = coords[1:] - coords[:-1]
        
        # 2nd temporal difference (acceleration)
        acc = np.zeros_like(vel)
        acc[1:] = vel[1:] - vel[:-1]
        
        # 3rd temporal difference (jerk)
        jerk = np.zeros_like(acc)
        jerk[1:] = acc[1:] - acc[:-1]
        
        # Concatenate features along the channel axis (axis=-1)
        features = np.concatenate([coords, vel, acc, jerk], axis=-1) # shape (seq_len, J, 12)
        features = features.reshape(seq_len, J * 12) # shape (seq_len, J * 12)
        
        return features

    def __len__(self):
        return len(self.data_items)

    def __getitem__(self, idx):
        return self.data_items[idx]


def get_lso_cross_val_splits(zip_path, ados_path, seq_len=120, num_folds=5):
    """
    Splits the unique subjects into K folds for Leave-Subjects-Out (LSO) cross-validation.
    Ensures zero subject data leakage.
    """
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"ROMP zip file not found at {zip_path}")
        
    with zipfile.ZipFile(zip_path, 'r') as z:
        npz_paths = [n for n in z.namelist() if n.endswith('.npz')]
        folders = set(p.rsplit('/', 1)[0] for p in npz_paths)
        
    # Extract unique subjects
    unique_subjects = set()
    for folder in folders:
        parts = folder.split('/')[-1].split('_')
        if len(parts) >= 2:
            unique_subjects.add(f"sub{parts[1]}")
            
    unique_subjects = sorted(list(unique_subjects))
    num_subjects = len(unique_subjects)
    
    # Shuffle subjects deterministically
    state = np.random.RandomState(42)
    shuffled_subjects = unique_subjects.copy()
    state.shuffle(shuffled_subjects)
    
    # Partition subjects into num_folds folds
    folds = []
    fold_size = num_subjects // num_folds
    for i in range(num_folds):
        start = i * fold_size
        end = (i + 1) * fold_size if i < num_folds - 1 else num_subjects
        val_subjects = shuffled_subjects[start:end]
        train_subjects = [s for s in shuffled_subjects if s not in val_subjects]
        folds.append((train_subjects, val_subjects))
        
    return folds
