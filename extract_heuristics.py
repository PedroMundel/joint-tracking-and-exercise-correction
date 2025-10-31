# heuristic_rule_extractor_improved.py
"""
Versão melhorada do extrator de heurísticas com features mais discriminativas
e árvores mais profundas para capturar padrões complexos de movimento.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from textwrap import indent
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 1. Data loading & basic cleaning
# ---------------------------------------------------------------------------

def load_csv(path: Path) -> pd.DataFrame:
    """Load CSV, coerce numeric columns, drop frames sem dados numéricos."""
    try:
        df = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError) as e:
        raise ValueError(f"Error loading CSV: {e}")
    
    if df.empty:
        raise ValueError("CSV file is empty")
    
    required_cols = ['frame', 'execution', 'error_type']
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    df['error_type'] = df['error_type'].str.rsplit(' ', n=1).str[0]
    
    numeric_cols = df.columns[3:]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    
    if len(numeric_cols) > 0:
        df = df.dropna(subset=numeric_cols, how="all").reset_index(drop=True)
    
    if df.empty:
        raise ValueError("No valid data remaining after cleaning")
    
    return df

# ---------------------------------------------------------------------------
# 2. Enhanced temporal feature engineering
# ---------------------------------------------------------------------------

_TIME_RE = re.compile(r"_(\d+\.\d+)\.jpg$")

def _parse_timestamp(frame_name: str) -> float:
    """Extract seconds from frame_00012_3.000.jpg → 3.000."""
    if pd.isna(frame_name) or not isinstance(frame_name, str):
        return np.nan
    m = _TIME_RE.search(frame_name)
    return float(m.group(1)) if m else np.nan

def add_enhanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds comprehensive temporal and coordination features."""
    df = df.copy()
    
    print("[info] Computing enhanced movement features...")
    
    # Create sequence identifier
    df["seq_id"] = df["frame"].str.replace(r"_frame.*", "", regex=True)
    df["t"] = df["frame"].apply(_parse_timestamp)
    
    # Remove rows with invalid timestamps
    df = df.dropna(subset=["t"])
    
    if df.empty:
        print("[warning] No valid timestamps found")
        return df.drop(columns=["seq_id", "t"], errors="ignore")
    
    # Sort by sequence and time
    df = df.sort_values(["seq_id", "t"]).reset_index(drop=True)
    
    # 1. Basic velocities and accelerations
    for side in ("le", "re"):
        angle_col = f"ang_{side}"
        vel_col = f"vel_{side}"
        acc_col = f"acc_{side}"
        
        if angle_col in df.columns:
            # Velocity (first derivative)
            angle_diff = df.groupby("seq_id")[angle_col].diff()
            time_diff = df.groupby("seq_id")["t"].diff()
            velocity = np.where(time_diff != 0, angle_diff / time_diff, 0)
            df[vel_col] = velocity
            
            # Acceleration (second derivative)
            vel_diff = df.groupby("seq_id")[vel_col].diff()
            acceleration = np.where(time_diff != 0, vel_diff / time_diff, 0)
            df[acc_col] = acceleration
    
    # 2. Coordination features
    if "ang_le" in df.columns and "ang_re" in df.columns:
        # Angle difference (symmetry)
        df["angle_diff"] = abs(df["ang_le"] - df["ang_re"])
        
        # Velocity coordination
        if "vel_le" in df.columns and "vel_re" in df.columns:
            df["vel_diff"] = abs(df["vel_le"] - df["vel_re"])
            df["vel_ratio"] = np.where(df["vel_re"] != 0, 
                                     df["vel_le"] / df["vel_re"], 
                                     0)
            # Velocity correlation (same direction?)
            df["vel_sync"] = df["vel_le"] * df["vel_re"]
    
    # 3. Movement phases and patterns
    for side in ("le", "re"):
        vel_col = f"vel_{side}"
        if vel_col in df.columns:
            # Movement direction
            df[f"direction_{side}"] = np.sign(df[vel_col])
            
            # Movement intensity (absolute velocity)
            df[f"intensity_{side}"] = abs(df[vel_col])
            
            # Movement changes (velocity reversals)
            direction_changes = df.groupby("seq_id")[f"direction_{side}"].diff()
            df[f"direction_change_{side}"] = abs(direction_changes)
    
    # 4. Statistical features over time windows
    window_size = 5  # frames
    for side in ("le", "re"):
        angle_col = f"ang_{side}"
        vel_col = f"vel_{side}"
        
        if angle_col in df.columns:
            # Rolling statistics for angles
            rolling_angle = df.groupby("seq_id")[angle_col].rolling(window_size, min_periods=1)
            df[f"angle_std_{side}"] = rolling_angle.std().values
            df[f"angle_range_{side}"] = (rolling_angle.max() - rolling_angle.min()).values
            
        if vel_col in df.columns:
            # Rolling statistics for velocities
            rolling_vel = df.groupby("seq_id")[vel_col].rolling(window_size, min_periods=1)
            df[f"vel_std_{side}"] = rolling_vel.std().values
            df[f"vel_mean_{side}"] = rolling_vel.mean().values
    
    # 5. Exercise-specific features
    if "ang_le" in df.columns and "ang_re" in df.columns:
        # Total range of motion
        df["total_rom"] = df["ang_le"] + df["ang_re"]
        
        # Flexion level (assuming higher angles = more flexed)
        df["flexion_level"] = (df["ang_le"] + df["ang_re"]) / 2
        
        # Asymmetry index
        df["asymmetry"] = abs(df["ang_le"] - df["ang_re"]) / (df["ang_le"] + df["ang_re"] + 1e-6)
    
    # Clean up temporary columns
    df = df.drop(columns=["seq_id", "t"], errors="ignore")
    
    # Fill any remaining NaN values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    
    return df

# ---------------------------------------------------------------------------
# 3. Enhanced training with feature selection
# ---------------------------------------------------------------------------

def select_best_features(X: pd.DataFrame, y: pd.Series, k: int = 15) -> Tuple[pd.DataFrame, List[str]]:
    """Select the most discriminative features."""
    if len(X.columns) <= k:
        return X, list(X.columns)
    
    selector = SelectKBest(score_func=f_classif, k=k)
    X_selected = selector.fit_transform(X, y)
    
    selected_features = [X.columns[i] for i in selector.get_support(indices=True)]
    X_selected_df = pd.DataFrame(X_selected, columns=selected_features, index=X.index)
    
    print(f"[info] Selected {len(selected_features)} best features from {len(X.columns)}")
    
    return X_selected_df, selected_features

def train_enhanced_trees(df: pd.DataFrame) -> Tuple[DecisionTreeClassifier, DecisionTreeClassifier, List[str], Dict[int, str]]:
    """Train enhanced decision trees with better parameters and feature selection."""
    feature_cols = [c for c in df.columns if c not in ("frame", "execution", "error_type")]
    
    if not feature_cols:
        raise ValueError("No feature columns found")
    
    print(f"[info] Total features available: {len(feature_cols)}")
    
    # Prepare base features
    X_base = df[feature_cols].fillna(0)
    y_exec = df["execution"].astype(int)

    # Verificar se temos pelo menos 2 classes
    unique_classes = y_exec.unique()
    if len(unique_classes) < 2:
        print(f"[warning] Only {len(unique_classes)} execution class found. Using simpler tree.")
        correct_tree = DecisionTreeClassifier(max_depth=1, random_state=0)
    else:
        correct_tree = DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=0,
            criterion='gini',
            max_features='sqrt'
        )
    
    # Feature selection for correct/wrong classification
    X_selected, selected_features = select_best_features(X_base, y_exec, k=15)
    
    # Train correct vs wrong classifier with better parameters
    correct_tree = DecisionTreeClassifier(
        max_depth=5,  # Increased depth
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=0,
        criterion='gini',
        max_features='sqrt'  # Feature subsampling
    )
    correct_tree.fit(X_selected, y_exec)

    # Train error type classifier on wrong executions only
    wrong_mask = df["execution"] == 0
    wrong_df = df[wrong_mask].copy()
    
    if wrong_df.empty:
        print("[warning] No incorrect executions found for error classification")
        # Create dummy tree
        error_tree = DecisionTreeClassifier(max_depth=1, random_state=0)
        if len(y_err.unique()) > 1:
            error_tree.fit(X_wrong_selected, y_err)
            err_mapping = dict(enumerate(wrong_df["error_type"].cat.categories))
        else:
            # Apenas 1 tipo de erro
            error_tree = DecisionTreeClassifier(max_depth=1, random_state=0)
            error_tree.fit(X_wrong_selected[:1], [0])
            err_mapping = {0: wrong_df["error_type"].iloc[0]}
    else:
        # Clean error_type column
        wrong_df["error_type"] = wrong_df["error_type"].fillna("unknown")
        wrong_df["error_type"] = wrong_df["error_type"].astype("category")
        
        X_wrong = wrong_df[selected_features].fillna(0)  # Use same selected features
        y_err = wrong_df["error_type"].cat.codes
        
        # Feature selection for error classification
        if len(X_wrong) > 10:  # Only if we have enough samples
            X_wrong_selected, error_features = select_best_features(X_wrong, y_err, k=10)
        else:
            X_wrong_selected = X_wrong
            error_features = selected_features
        
        error_tree = DecisionTreeClassifier(
            max_depth=4,
            min_samples_split=5,
            min_samples_leaf=3,
            random_state=0,
            criterion='gini'
        )
        error_tree.fit(X_wrong_selected, y_err)
        err_mapping = dict(enumerate(wrong_df["error_type"].cat.categories))
        
        # Update selected features for error tree
        selected_features = error_features

    return correct_tree, error_tree, selected_features, err_mapping

# ---------------------------------------------------------------------------
# 4. Enhanced code generation with better structure
# ---------------------------------------------------------------------------

def print_enhanced_rules(tree: DecisionTreeClassifier, feature_names: List[str], title: str) -> None:
    """Print human-readable decision tree rules with feature importance."""
    print(f"\n{title}")
    print("=" * len(title))
    
    try:
        # Feature importance
        importances = tree.feature_importances_
        feature_importance = list(zip(feature_names, importances))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        print("Top 5 Most Important Features:")
        for feat, imp in feature_importance[:5]:
            print(f"  {feat}: {imp:.3f}")
        
        print("\nDecision Rules:")
        txt = export_text(tree, feature_names=feature_names)
        print(indent(txt, "    "))
        
    except Exception as e:
        print(f"[error] Could not export tree rules: {e}")

def generate_optimized_function(tree: DecisionTreeClassifier,
                               feature_names: List[str],
                               class_labels: Dict[int, Any],
                               func_name: str) -> str:
    """Convert decision tree into optimized Python function with better structure."""
    from sklearn.tree import _tree
    
    tree_ = tree.tree_
    indent_unit = "    "
    
    # Get feature importance for comments (com proteção)
    try:
        importances = tree.feature_importances_
        feat_importance = dict(zip(feature_names, importances))
    except:
        feat_importance = {feat: 0.0 for feat in feature_names}

    def recurse(node: int, depth: int) -> str:
        indent_str = indent_unit * depth
        
        if tree_.feature[node] == _tree.TREE_UNDEFINED:
            # Leaf node - CORREÇÃO AQUI
            values = tree_.value[node][0]
            
            # Encontrar a classe com mais amostras
            if len(values) > 0:
                label_idx = int(np.argmax(values))
                label = class_labels.get(label_idx, "unknown")
                confidence = float(np.max(values) / np.sum(values)) if np.sum(values) > 0 else 1.0
            else:
                label = class_labels.get(0, "unknown") 
                confidence = 1.0
            
            comment = f"  # confidence: {confidence:.2f}"
            return f"{indent_str}return {repr(label)}{comment}\n"
        
        # Proteção para features inválidas
        if tree_.feature[node] >= len(feature_names):
            return f"{indent_str}return {repr(class_labels.get(0, 'unknown'))}\n"
            
        feat = feature_names[tree_.feature[node]]
        thr = tree_.threshold[node]
        importance = feat_importance.get(feat, 0.0)
        
        left_rule = recurse(tree_.children_left[node], depth + 1)
        right_rule = recurse(tree_.children_right[node], depth + 1)
        
        feat_comment = f"  # importance: {importance:.3f}"
        
        return (
            f"{indent_str}if {feat} <= {thr:.3f}:{feat_comment}\n"
            f"{left_rule}"
            f"{indent_str}else:  # {feat} > {thr:.3f}\n"
            f"{right_rule}"
        )

    args = ", ".join(feature_names)
    docstring = f'"""Enhanced heuristic from decision tree (depth={tree_.max_depth}, features={len(feature_names)})."""'
    
    return (
        f"def {func_name}({args}):\n"
        f"    {docstring}\n"
        f"{recurse(0, 1)}"
    )

def export_enhanced_heuristics(correct_tree: DecisionTreeClassifier,
                              error_tree: DecisionTreeClassifier,
                              feature_cols: List[str],
                              err_mapping: Dict[int, str],
                              out_path: Path) -> None:
    """Write enhanced heuristics.py with exported functions."""
    try:
        # Create class label mappings - CORREÇÃO AQUI
        exec_labels = {0: False, 1: True}
        
        # Garantir que temos as features corretas para cada árvore
        correct_features = feature_cols[:len(correct_tree.feature_importances_)] if hasattr(correct_tree, 'feature_importances_') else feature_cols
        error_features = feature_cols[:len(error_tree.feature_importances_)] if hasattr(error_tree, 'feature_importances_') else feature_cols
        
        fn_correct = generate_optimized_function(correct_tree, correct_features, exec_labels, "is_correct")
        fn_error = generate_optimized_function(error_tree, error_features, err_mapping, "infer_error_type")
        
        header = (
            "# Enhanced Auto-generated heuristics from decision trees\n"
            "# Generated by heuristic_rule_extractor_improved.py\n"
            "# Features include: velocities, accelerations, coordination, asymmetry\n\n"
            "import numpy as np\n\n"
        )
        
        # Resto do código permanece igual...
        helper_code = '''
def compute_features(ang_le, ang_re, vel_le=None, vel_re=None):
    """Helper function to compute derived features from basic angles and velocities."""
    features = {}
    
    # Basic features
    features.update({
        "ang_le": ang_le,
        "ang_re": ang_re,
        "vel_le": vel_le or 0,
        "vel_re": vel_re or 0
    })
    
    # Coordination features
    features["angle_diff"] = abs(ang_le - ang_re)
    features["total_rom"] = ang_le + ang_re
    features["flexion_level"] = (ang_le + ang_re) / 2
    features["asymmetry"] = abs(ang_le - ang_re) / (ang_le + ang_re + 1e-6)
    
    if vel_le is not None and vel_re is not None:
        features["vel_diff"] = abs(vel_le - vel_re)
        features["vel_ratio"] = vel_le / vel_re if vel_re != 0 else 0
        features["vel_sync"] = vel_le * vel_re
        features["intensity_le"] = abs(vel_le)
        features["intensity_re"] = abs(vel_re)
    
    return features

'''
        
        out_code = header + helper_code + fn_correct + "\n\n" + fn_error + "\n"
        out_path.write_text(out_code, encoding="utf-8")
        print(f"[info] Enhanced heuristics written to {out_path}")
        
    except Exception as e:
        print(f"[error] Failed to export heuristics: {e}")
        import traceback
        traceback.print_exc()  # Para debug      print(f"[error] Failed to export heuristics: {e}")

# ---------------------------------------------------------------------------
# 5. Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main function to extract enhanced heuristics from CSV data."""
    try:
        csv_path = PATH_CSV
        
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        
        print(f"[info] Loading data from {csv_path}")
        df = load_csv(csv_path)
        
        print(f"[info] Loaded {len(df)} rows with {len(df.columns)} columns")
        df = add_enhanced_features(df)
        
        print(f"[info] Enhanced features created. Total columns: {len(df.columns)}")
        
        print("[info] Training enhanced decision trees...")
        correct_tree, error_tree, feat_cols, err_map = train_enhanced_trees(df)
        
        print(f"[info] Selected feature columns: {feat_cols}")
        
        print_enhanced_rules(correct_tree, feat_cols, "ENHANCED RULES: Correct vs Wrong Execution")
        print_enhanced_rules(error_tree, feat_cols, "ENHANCED RULES: Error Type Classification")
        
        heur_path = csv_path.with_name("enhanced_heuristics.py")
        export_enhanced_heuristics(correct_tree, error_tree, feat_cols, err_map, heur_path)
        
        print(f"\n[success] Enhanced heuristic extraction completed!")
        print(f"[info] Generated {len(feat_cols)} feature-based heuristics")
        
    except Exception as e:
        print(f"[error] Failed to extract heuristics: {e}")
        return

if __name__ == "__main__":
    ROOT = Path(__file__).parent
    FEATURE_DIR = ROOT / "outputs"
    OUT_DIR = ROOT
    OUT_DIR.mkdir(exist_ok=True)

    PATH_CSV = FEATURE_DIR / "features.csv"
    main()