"""
Script para extrair features de keypoints JSON e salvar em CSV.
Features extraídas (apenas ombros, cotovelos, punhos, quadris):
- Ângulo de juntas (cotovelo e ombro)
- Distâncias entre juntas
- Velocidade angular ((delta)ângulo/(delta)t)
- ROM (alcance de movimento) e assimetria bilateral
- Normalização por proxy de tamanho corporal (distância ombro–quadril)
- Posições relativas ao eixo da linha de ombros
- Ângulo da linha de ombros e da linha de quadris
"""

import json
import re
import csv
import math
from pathlib import Path
import numpy as np

# --- CONFIGURAÇÃO DE DIRETÓRIOS -------------------------------------------
BASE_DIR     = Path(__file__).parent
CONTENT_DIR  = BASE_DIR / "content"
PICKFRAMES   = CONTENT_DIR / "PICKFRAMES"
OUT_DIR      = BASE_DIR / "outputs"
PRED_JSON    = OUT_DIR / "relabelled_keypoints.json"
OUTPUT_CSV   = OUT_DIR / "features.csv"

# --- MAPA DE JOINT INDICES (COCO) ----------------------------------------
JOINT_MAP = {
    'left_shoulder': 5, 'right_shoulder': 6,
    'left_elbow': 7,    'right_elbow': 8,
    'left_wrist': 9,    'right_wrist': 10,
    'left_hip': 11,     'right_hip': 12
}

# --- PARÂMETROS DE FILTRAGEM ---------------------------------------------
PROXY_THRESHOLD = 0.2  # tolerância relativa (20%) para proxy ombro→quadril

# --- FUNÇÕES AUXILIARES --------------------------------------------------
def compute_angle(a, b, c):
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-8)
    return math.degrees(math.acos(np.clip(cos_a, -1.0, 1.0)))

def compute_distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def project_to_shoulder_frame(pt, ls, rs):
    v = np.array(rs) - np.array(ls)
    e1 = v / (np.linalg.norm(v) + 1e-8)
    e2 = np.array([-e1[1], e1[0]])
    rel = np.array(pt) - np.array(ls)
    return float(np.dot(rel, e1)), float(np.dot(rel, e2))

def extract_timestamp(fn):
    m = re.search(r'_(\d+\.\d+)\.jpg$', fn)
    return float(m.group(1)) if m else None

def parse_filename(fn):
    parts = fn[:-4].split('_')
    exec_flag = int(parts[1]) if len(parts)>1 and parts[1].isdigit() else 1
    error_type = ''
    if exec_flag == 0 and 'frame' in parts:
        error_type = ' '.join(parts[2:parts.index('frame')])
    return exec_flag, error_type

def unify_keypoints(item):
    kp = item.get('keypoints', item)
    if isinstance(kp, dict):
        return {j: kp[j] for j in JOINT_MAP if j in kp}
    if isinstance(kp, list):
        coords = {}
        for name, idx in JOINT_MAP.items():
            base = idx*3
            if base+1 < len(kp):
                coords[name] = [kp[base], kp[base+1]]
        return coords
    return {}

# --- MAIN ----------------------------------------------------------------
def main():
    OUT_DIR.mkdir(exist_ok=True)

    # carrega JSON
    with open(PRED_JSON, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # unifica items
    if isinstance(data, dict):
        items = [{'file_name': fn, 'keypoints': val} for fn, val in data.items()]
    elif isinstance(data, list):
        items = data
    else:
        print("Formato de JSON não suportado.")
        return

    # calcular mediana proxy por vídeo
    proxy_map = {}
    for it in items:
        fn = Path(it['file_name']).name
        kp = unify_keypoints(it)
        if 'left_shoulder' in kp and 'left_hip' in kp:
            proxy = compute_distance(kp['left_shoulder'], kp['left_hip'])
            vid = Path(it['file_name']).parent.name
            proxy_map.setdefault(vid, []).append(proxy)
    medians = {vid: float(np.median(vals)) for vid, vals in proxy_map.items()}

    records = []
    prev_ang, prev_ts = {}, {}

    for it in items:
        rel_path = it['file_name']
        fn = Path(rel_path).name
        vid = Path(rel_path).parent.name
        kp = unify_keypoints(it)

        # proxy de tamanho e filtro opcional
        proxy = None
        if 'left_shoulder' in kp and 'left_hip' in kp:
            proxy = compute_distance(kp['left_shoulder'], kp['left_hip'])
            med = medians.get(vid, proxy)
            if med and abs(proxy - med)/med > PROXY_THRESHOLD:
                continue

        ts = extract_timestamp(fn)
        exec_flag, err = parse_filename(fn)
        rec = {'frame': rel_path, 'execution': exec_flag, 'error_type': err}

        # ângulos de junta
        rec['ang_le']  = compute_angle(kp['left_shoulder'], kp['left_elbow'], kp['left_wrist']) if all(j in kp for j in ['left_shoulder','left_elbow','left_wrist']) else None
        rec['ang_re']  = compute_angle(kp['right_shoulder'], kp['right_elbow'], kp['right_wrist']) if all(j in kp for j in ['right_shoulder','right_elbow','right_wrist']) else None
        rec['ang_lsh'] = compute_angle(kp['left_elbow'], kp['left_shoulder'], kp['left_hip']) if all(j in kp for j in ['left_elbow','left_shoulder','left_hip']) else None
        rec['ang_rsh'] = compute_angle(kp['right_elbow'], kp['right_shoulder'], kp['right_hip']) if all(j in kp for j in ['right_elbow','right_shoulder','right_hip']) else None

        # distâncias e normalização
        if all(j in kp for j in ['left_shoulder','left_elbow']):
            d_ls_le = compute_distance(kp['left_shoulder'], kp['left_elbow'])
            rec['d_ls_le'] = d_ls_le
            rec['nd_ls_le'] = d_ls_le/proxy if proxy else None
        else:
            rec['d_ls_le'] = rec['nd_ls_le'] = None
        if all(j in kp for j in ['left_elbow','left_wrist']):
            d_le_lw = compute_distance(kp['left_elbow'], kp['left_wrist'])
            rec['d_le_lw'] = d_le_lw
            rec['nd_le_lw'] = d_le_lw/proxy if proxy else None
        else:
            rec['d_le_lw'] = rec['nd_le_lw'] = None

        # projeção relativa
        if all(j in kp for j in ['left_elbow','left_shoulder','right_shoulder']):
            rec['rel_le_x'], rec['rel_le_y'] = project_to_shoulder_frame(kp['left_elbow'], kp['left_shoulder'], kp['right_shoulder'])
        else:
            rec['rel_le_x'] = rec['rel_le_y'] = None
        if all(j in kp for j in ['left_wrist','left_shoulder','right_shoulder']):
            rec['rel_lw_x'], rec['rel_lw_y'] = project_to_shoulder_frame(kp['left_wrist'], kp['left_shoulder'], kp['right_shoulder'])
        else:
            rec['rel_lw_x'] = rec['rel_lw_y'] = None

        # ângulos da linha de ombros e quadris
        rec['ang_sh_line']  = math.degrees(math.atan2(kp['right_shoulder'][1]-kp['left_shoulder'][1], kp['right_shoulder'][0]-kp['left_shoulder'][0])) if all(j in kp for j in ['left_shoulder','right_shoulder']) else None
        rec['ang_hip_line'] = math.degrees(math.atan2(kp['right_hip'][1]-kp['left_hip'][1], kp['right_hip'][0]-kp['left_hip'][0])) if all(j in kp for j in ['left_hip','right_hip']) else None

        # velocidade angular (cotovelos)
        rec['vel_le'] = None
        if rec['ang_le'] is not None and 'left_elbow' in prev_ang and ts and prev_ts.get('le'):
            dt = ts - prev_ts['le']
            if dt>1e-3: rec['vel_le'] = (rec['ang_le'] - prev_ang['left_elbow'])/dt
        rec['vel_re'] = None
        if rec['ang_re'] is not None and 'right_elbow' in prev_ang and ts and prev_ts.get('re'):
            dt = ts - prev_ts['re']
            if dt>1e-3: rec['vel_re'] = (rec['ang_re'] - prev_ang['right_elbow'])/dt
        if rec['ang_le'] is not None: prev_ang['left_elbow'], prev_ts['le'] = rec['ang_le'], ts
        if rec['ang_re'] is not None: prev_ang['right_elbow'], prev_ts['re'] = rec['ang_re'], ts

        records.append(rec)

    # ROM e assimetria bilateral (somente se ambos presentes)
    le_vals = [r['ang_le'] for r in records if r['ang_le'] is not None]
    re_vals = [r['ang_re'] for r in records if r['ang_re'] is not None]
    if le_vals and re_vals and abs((max(le_vals)-min(le_vals)) - (max(re_vals)-min(re_vals))) > 10:
        for r in records:
            if r['execution'] == 1:
                r['error_type'] = 'Assimetria bilateral no movimento'

    # grava CSV
    if records:
        with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            for r in records:
                writer.writerow(r)
    print(f"Processados {len(records)} frames. CSV gerado em {OUTPUT_CSV}")

if __name__ == '__main__':
    main()
