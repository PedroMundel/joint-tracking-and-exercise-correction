""" 
Pipeline Completo para Classificação de Exercícios (janelas temporais)
"""

# %%
# Imports e Configurações Iniciais
import gc
gc.collect()

# %%
from pathlib import Path
import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import xgboost as xgb
from IPython.display import display
import optuna

from onnxmltools.convert.common.data_types import FloatTensorType
import onnxruntime as rt
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxmltools
from tqdm import tqdm
import matplotlib.pyplot as plt
import onnx


def load_frame_features(path_csv: str) -> pd.DataFrame:
    """Carrega CSV com coluna 'frame' e extrai video_id e frame_index, codifica labels"""
    df = pd.read_csv(path_csv)
    
    # Renomeia execution para label se necessário
    if 'execution' in df.columns:
        df = df.rename(columns={'execution': 'label'})
    
    # Garante que label seja inteiro
    if 'label' in df.columns:
        df['label'] = df['label'].astype(int)
    
    # Codifica error_type apenas se existir
    if 'error_type' in df.columns:
        df['error_type'] = df['error_type'].fillna('unknown')
        df['error_type'], unique = pd.factorize(df['error_type'])
    else:
        df['error_type'] = 0
    

    # Extrai video_id e frame_index se não existirem
    if 'video_id' not in df.columns or 'frame_index' not in df.columns:
        if 'frame' in df.columns:
            names = df['frame'].str.replace(r"\.[^.]+$", "", regex=True)
            parts = names.str.rsplit('_frame_', n=1)
            df['video_id'] = parts.str[0]
            df['frame_index'] = pd.to_numeric(parts.str[1].str.extract(r"(\d+)")[0], errors='coerce')
            
            df = df.dropna(subset=['frame_index'])
            df['frame_index'] = df['frame_index'].astype(int)
        else:
            raise KeyError("Necessário ter 'frame' no CSV para extrair vídeo e índice.")
    
    return df


def extract_window_features(df: pd.DataFrame, window_size: int = 10, step: int = 5) -> pd.DataFrame:
    """Constrói janelas de tamanho `window_size` com passo `step` para cada vídeo."""
    feat_cols = [c for c in df.columns if c not in ['video_id', 'frame_index', 'frame', 'label', 'error_type']]
    
    if not feat_cols:
        raise ValueError("Nenhuma coluna de feature encontrada no DataFrame")
    
    rows = []
    videos_processed = 0
    
    for vid, group in df.groupby('video_id'):
        grp = group.sort_values('frame_index').reset_index(drop=True)
        
        if len(grp) < window_size:
            print(f"Aviso: Vídeo {vid} tem apenas {len(grp)} frames, menor que window_size={window_size}")
            continue
            
        feats = grp[feat_cols].values
        labels = grp['label'].values.astype(int)
        errors = grp['error_type'].values.astype(int)
        errors = np.where(errors < 0, 0, errors)
        
        for start in range(0, len(feats) - window_size + 1, step):
            win = feats[start:start+window_size]
            vec = win.flatten()
            
            lab = np.bincount(labels[start:start+window_size]).argmax()
            err = np.bincount(errors[start:start+window_size]).argmax()
            
            rows.append([vid, start] + vec.tolist() + [lab, err])
        
        videos_processed += 1
    
    print(f"Processados {videos_processed} vídeos, geradas {len(rows)} janelas")
    
    col_names = ['video_id', 'window_start'] + \
                [f'f{w}_{c}' for w in range(window_size) for c in feat_cols] + \
                ['label', 'error_type']
    
    return pd.DataFrame(rows, columns=col_names)


def normalize_features(df: pd.DataFrame, method: str = 'zscore') -> pd.DataFrame:
    """Normaliza features de janelas e salva o scaler."""
    cols = [c for c in df.columns if c not in ['video_id', 'window_start', 'label', 'error_type']]
    
    if not cols:
        raise ValueError("Nenhuma coluna de feature para normalizar")
    
    scaler = StandardScaler() if method == 'zscore' else MinMaxScaler()
    df_scaled = df.copy()
    df_scaled[cols] = scaler.fit_transform(df[cols])
    
    joblib.dump(scaler, 'scaler.pkl')
    print(f"Scaler {method} salvo em 'scaler.pkl'")
    
    return df_scaled


def remove_outliers(df: pd.DataFrame, method: str = 'iforest', contamination: float = 0.05) -> pd.DataFrame:
    """Remove outliers usando Isolation Forest ou Local Outlier Factor"""
    cols = [c for c in df.columns if c not in ['video_id', 'window_start', 'label', 'error_type']]
    X = df[cols]
    
    print(f"Dataset antes da remoção de outliers: {len(df)} amostras")
    
    if method == 'iforest':
        clf = IsolationForest(contamination=contamination, random_state=42)
        mask = clf.fit_predict(X) == 1
    else:
        clf = LocalOutlierFactor(contamination=contamination)
        mask = clf.fit_predict(X) == 1
    
    df_clean = df.loc[mask].reset_index(drop=True)
    print(f"Dataset após remoção de outliers: {len(df_clean)} amostras ({len(df) - len(df_clean)} removidas)")
    
    return df_clean


def co_teaching_train(X: np.ndarray, y: np.ndarray, noise_rate: float = 0.2, 
                      num_iter: int = 5, params: dict = None) -> tuple:
    """Treina dois modelos XGBoost em esquema de Co-Teaching"""
    n = X.shape[0]
    keep_rate = 1 - noise_rate
    idx = np.arange(n)
    
    # Parâmetros padrão simplificados
    default_params = {'random_state': 42}
    if params:
        default_params.update(params)
    
    m1 = xgb.XGBClassifier(**default_params)
    m2 = xgb.XGBClassifier(**default_params)
    
    cur_idx = idx.copy()
    
    print(f"Iniciando Co-Teaching com {num_iter} iterações, keep_rate={keep_rate}")
    
    for iter_num in range(num_iter):
        print(f"  Iteração {iter_num + 1}/{num_iter}, usando {len(cur_idx)} amostras")
        
        m1.fit(X[cur_idx], y[cur_idx])
        m2.fit(X[cur_idx], y[cur_idx])
        
        prob1 = m1.predict_proba(X)
        prob2 = m2.predict_proba(X)
        
        loss1 = -np.log(np.clip(prob1[np.arange(n), y], 1e-15, 1-1e-15))
        loss2 = -np.log(np.clip(prob2[np.arange(n), y], 1e-15, 1-1e-15))
        
        k = max(1, int(keep_rate * n))
        idx1 = np.argsort(loss2)[:k]
        idx2 = np.argsort(loss1)[:k]
        
        cur_idx = np.unique(np.concatenate([idx1, idx2]))
    
    print(f"Retreino final com {len(cur_idx)} amostras filtradas")
    m1.fit(X[cur_idx], y[cur_idx])
    m2.fit(X[cur_idx], y[cur_idx])
    
    return m1, m2


def tune_hyperparameters(X: np.ndarray, y: np.ndarray, n_trials: int = 40) -> dict:
    """Otimização de hiperparâmetros usando Optuna"""
    print(f"Iniciando tuning com {n_trials} trials")
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 1.0, log=True),
            'random_state': 42
        }
        
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
        scores = []
        
        for train_idx, val_idx in cv.split(X, y):
            clf = xgb.XGBClassifier(**params)
            clf.fit(X[train_idx], y[train_idx])
            preds = clf.predict(X[val_idx])
            scores.append(f1_score(y[val_idx], preds, average='macro'))
        
        return np.mean(scores)
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    print(f"Melhor F1-score: {study.best_value:.4f}")
    print("Melhores parâmetros:", study.best_params)
    
    return study.best_params


def train_and_evaluate_from_state(state: dict) -> dict:
    """Treina e avalia modelos, identifica predições de baixa confiança"""
    df = state['df']
    X = df.drop(columns=['video_id', 'window_start', 'label', 'error_type']).values
    y = df['label'].values
    e = df['error_type'].values
    
    state.update(X=X, y=y, feature_dim=X.shape[1])
    
    X_train, X_test, y_train, y_test, e_train, e_test = train_test_split(
        X, y, e, test_size=0.2, stratify=y, random_state=42
    )
    
    print(f"Treino: {len(X_train)} amostras, Teste: {len(X_test)} amostras")
    
    models = state['models']
    proba1 = models[0].predict_proba(X_test)
    proba2 = models[1].predict_proba(X_test)
    
    proba_ensemble = (proba1 + proba2) / 2
    preds = np.argmax(proba_ensemble, axis=1)
    
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='macro')
    cm = confusion_matrix(y_test, preds)
    
    print(f"→ Accuracy: {acc:.4f}, F1-macro: {f1:.4f}")
    print("→ Matriz de Confusão:")
    print(cm)
    
    if len(np.unique(e_test)) > 1:
        print("→ Acurácia por tipo de erro:")
        for error_type in np.unique(e_test):
            mask = e_test == error_type
            if np.sum(mask) > 0:
                acc_et = accuracy_score(y_test[mask], preds[mask])
                print(f"   Tipo {error_type}: {acc_et:.3f} ({np.sum(mask)} amostras)")
    
    confidence_threshold = 0.6
    max_confidence = np.max(proba_ensemble, axis=1)
    low_conf_idx = np.where(max_confidence < confidence_threshold)[0]
    
    print(f"→ Predições de baixa confiança (<{confidence_threshold}): {len(low_conf_idx)}/{len(X_test)}")
    
    if len(low_conf_idx) > 0:
        df_low_conf = pd.DataFrame({
            'index': low_conf_idx,
            'true_label': y_test[low_conf_idx],
            'pred_label': preds[low_conf_idx],
            'confidence': max_confidence[low_conf_idx],
            'error_type': e_test[low_conf_idx]
        })
        display(df_low_conf.head(10))
    
    return {
        'accuracy': acc,
        'f1_macro': f1,
        'confusion_matrix': cm.tolist(),
        'low_confidence_count': len(low_conf_idx)
    }


def export_raw_onnx(models: tuple, feature_dim: int, raw_path: str = 'model_raw.onnx') -> str:
    """Exporta o primeiro modelo XGBoost (passado em tupla) para ONNX sem quantização"""
    try:
        # Extrai o modelo da tupla, garantindo compatibilidade
        model = models[0] if isinstance(models, tuple) else models

        # Define os tipos de entrada para conversão
        initial_types = [('float_input', FloatTensorType([None, feature_dim]))]
        
        print("Convertendo XGBoost para ONNX sem quantização...")
        
        # Converte o booster do XGBoost para ONNX
        onx = onnxmltools.convert_xgboost(model.get_booster(), initial_types=initial_types)
        
        # Ajusta domínio dos opsets padrão, se necessário
        model_proto = onx
        for imp in model_proto.opset_import:
            if imp.domain == '':
                imp.domain = 'ai.onnx'

        # Garante que o opset ai.onnx.ml esteja presente
        from onnx import helper
        ml_opset = helper.make_opsetid('ai.onnx.ml', 1)
        if not any(i.domain == 'ai.onnx.ml' for i in model_proto.opset_import):
            model_proto.opset_import.append(ml_opset)

        # Salva o modelo ONNX bruto usando onnxmltools para garantir compatibilidade
        onnxmltools.utils.save_model(model_proto, raw_path)
        
        print(f"✓ Modelo ONNX bruto salvo em: {raw_path}")
        
        # Exibe tamanho do arquivo
        import os
        if os.path.exists(raw_path):
            file_size = os.path.getsize(raw_path) / (1024 * 1024)
            print(f"  Tamanho do arquivo: {file_size:.2f} MB")
        
        return raw_path

    except Exception as e:
        print(f"Erro na exportação ONNX: {str(e)}")
        raise


def plot_decision_tree(model: xgb.XGBClassifier, feature_dim: int, output_dir: Path, tree_index: int = 0) -> Path:
    """Plota a árvore de decisão e salva no diretório de saída"""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        plt.figure(figsize=(20, 12))
        xgb.plot_tree(model, num_trees=tree_index)
        plt.title(f"Árvore de Decisão - Tree {tree_index}")
        plt.tight_layout()
        
        plot_path = output_dir / f'decision_tree_{tree_index}.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Árvore de decisão salva em: {plot_path}")
        return plot_path
        
    except Exception as e:
        print(f"Erro ao plotar árvore: {str(e)}")
        return output_dir / 'tree_plot_failed.txt'


def predict_frame(features: np.ndarray, onnx_model_path: str = 'model_q.onnx') -> tuple:
    """Carrega scaler, normaliza features e executa inferência ONNX"""
    try:
        scaler = joblib.load('scaler.pkl')
        
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        feature_names = getattr(scaler, 'feature_names_in_', None)
        if feature_names is not None:
            df_feat = pd.DataFrame(features, columns=feature_names)
            X_normalized = scaler.transform(df_feat).astype(np.float32)
        else:
            X_normalized = scaler.transform(features).astype(np.float32)
        
        sess = rt.InferenceSession(onnx_model_path)
        input_name = sess.get_inputs()[0].name
        
        outputs = sess.run(None, {input_name: X_normalized})
        
        if len(outputs) > 1:
            probabilities = outputs[1][0]
        else:
            probabilities = outputs[0][0]
        
        confidence = float(np.max(probabilities))
        predicted_label = int(np.argmax(probabilities))
        
        confidence_threshold = 0.6
        if confidence < confidence_threshold:
            return ('incerto', confidence)
        
        return (predicted_label, confidence)
        
    except Exception as e:
        print(f"Erro na inferência: {str(e)}")
        return ('erro', 0.0)


def benchmark_inference(path_csv: str, onnx_path: str, n_samples: int = 100) -> dict:
    """Testa performance de inferência em múltiplas amostras"""
    try:
        print("Carregando dados para benchmark...")
        df = load_frame_features(path_csv)
        df_windows = extract_window_features(df)
        
        n_test = min(n_samples, len(df_windows))
        df_test = df_windows.sample(n=n_test, random_state=42)
        
        X = df_test.drop(columns=['video_id', 'window_start', 'label', 'error_type']).values
        y_true = df_test['label'].values
        
        print(f"Testando inferência em {n_test} amostras...")
        
        times = []
        predictions = []
        confidences = []
        
        for i, sample in enumerate(X):
            start_time = time.time()
            pred_label, confidence = predict_frame(sample, onnx_path)
            end_time = time.time()
            
            times.append((end_time - start_time) * 1000)
            predictions.append(pred_label)
            confidences.append(confidence)
            
            if i == 0:
                print(f"  Primeira predição: {pred_label}, confiança: {confidence:.3f}")
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        print(f"→ Tempo médio de inferência: {avg_time:.2f} ± {std_time:.2f} ms")
        print(f"→ FPS estimado: {1000/avg_time:.1f}")
        
        df_results = pd.DataFrame({
            'true_label': y_true,
            'predicted': predictions,
            'confidence': confidences
        })
        
        valid_mask = ~df_results['predicted'].isin(['incerto', 'erro'])
        df_valid = df_results[valid_mask]
        
        if len(df_valid) > 0:
            conf_by_class = df_valid.groupby('true_label')['confidence'].agg(['mean', 'std', 'count'])
            print("→ Confiança por classe:")
            print(conf_by_class)
            
            return {
                'avg_time_ms': avg_time,
                'std_time_ms': std_time,
                'fps': 1000/avg_time,
                'confidence_stats': conf_by_class.to_dict(),
                'total_samples': n_test,
                'valid_predictions': len(df_valid)
            }
        else:
            print("Nenhuma predição válida encontrada")
            return {
                'avg_time_ms': avg_time,
                'std_time_ms': std_time,
                'fps': 1000/avg_time,
                'error': 'No valid predictions'
            }
            
    except Exception as e:
        print(f"Erro no benchmark: {str(e)}")
        return {'error': str(e)}


def run_pipeline_with_progress(path_csv: str, window_size: int = 10, 
                               step: int = 5, n_trials: int = 30) -> dict:
    """Executa pipeline completo com barra de progresso"""
    if not os.path.exists(path_csv):
        raise FileNotFoundError(f"Arquivo não encontrado: {path_csv}")
    
    steps = [
        ("Carregando CSV de frames", 
         lambda s: s.update(df=load_frame_features(path_csv))),
        
        ("Extraindo janelas temporais", 
         lambda s: s.update(df=extract_window_features(s['df'], window_size=window_size, step=step))),
        
        ("Removendo outliers", 
         lambda s: s.update(df=remove_outliers(s['df']))),
        
        ("Normalizando features", 
         lambda s: s.update(df=normalize_features(s['df']))),
        
        ("Preparando dados X e y", 
         lambda s: s.update(
             X=s['df'].drop(columns=['video_id', 'window_start', 'label', 'error_type']).values,
             y=s['df']['label'].values,
             feature_dim=s['df'].drop(columns=['video_id', 'window_start', 'label', 'error_type']).shape[1]
         )),
        
        ("Otimizando hiperparâmetros", 
         lambda s: s.update(best_params=tune_hyperparameters(s['X'], s['y'], n_trials=n_trials))),
        
        ("Treinando modelos Co-Teaching", 
         lambda s: s.update(models=co_teaching_train(s['X'], s['y'], params=s['best_params']))),
        
        ("Avaliando modelos", 
         lambda s: s.update(metrics=train_and_evaluate_from_state(s))),
        
        ("Plotando árvore de decisão", 
         lambda s: s.update(tree_plot=plot_decision_tree(s['models'][0], s['feature_dim'], Path('outputs')))),
        
        ("Exportando para ONNX", 
         lambda s: s.update(onnx_path=export_raw_onnx(s['models'], s['feature_dim']))),
        
        ("Testando inferência", 
         lambda s: s.update(benchmark=benchmark_inference(path_csv, s['onnx_path'])))
    ]
    
    state = {}
    
    print(f"\n Iniciando pipeline com janela={window_size}, passo={step}")
    print(f" Arquivo de entrada: {path_csv}")
    print("-" * 50)
    
    with tqdm(total=len(steps), desc='Pipeline') as pbar:
        for i, (description, function) in enumerate(steps):
            pbar.set_description(f"{description:<30}")
            
            try:
                function(state)
                pbar.update(1)
            except Exception as e:
                print(f"\nErro no step '{description}': {str(e)}")
                raise
    
    print("\n Pipeline concluído com sucesso!")
    
    if 'metrics' in state:
        print(f"Accuracy final: {state['metrics']['accuracy']:.4f}")
        print(f"F1-macro final: {state['metrics']['f1_macro']:.4f}")
    
    if 'benchmark' in state and 'avg_time_ms' in state['benchmark']:
        print(f"⚡ Tempo médio de inferência: {state['benchmark']['avg_time_ms']:.2f} ms")
    
    return state


# Execução principal
if __name__ == '__main__':
    ROOT = Path(__file__).parent
    OUT_DIR = ROOT / "outputs"
    OUT_DIR.mkdir(exist_ok=True)
    
    PATH_CSV = OUT_DIR / "features.csv"
    
    if not PATH_CSV.exists():
        print(f" Arquivo {PATH_CSV} não encontrado!")
        print(" Crie um arquivo CSV com as seguintes colunas mínimas:")
        print("   - frame: nome do frame (ex: video1_frame_001.jpg)")
        print("   - label: rótulo da execução (0 ou 1)")
        print("   - [features]: colunas numéricas com features extraídas")
        print("   - error_type (opcional): tipo de erro")
        exit(1)
    
    test_configs = [
        {"window_size": 10, "step": 5, "n_trials": 10},
        {"window_size": 15, "step": 5, "n_trials": 10},
        {"window_size": 20, "step": 10, "n_trials": 10}
    ]
    
    results = {}
    
    for i, config in enumerate(test_configs, 1):
        print(f"\n{'='*60}")
        print(f"CONFIGURAÇÃO {i}/{len(test_configs)}")
        print(f"Janela: {config['window_size']}, Passo: {config['step']}")
        print(f"Trials: {config['n_trials']}")
        print('='*60)
        
        try:
            result = run_pipeline_with_progress(
                path_csv=str(PATH_CSV),
                window_size=config['window_size'],
                step=config['step'],
                n_trials=config['n_trials']
            )
            
            config_name = f"w{config['window_size']}_s{config['step']}"
            results[config_name] = result
            
            if 'onnx_path' in result and os.path.exists(result['onnx_path']):
                new_onnx_path = OUT_DIR / f"model_{config_name}.onnx"
                os.rename(result['onnx_path'], new_onnx_path)
                result['onnx_path'] = str(new_onnx_path)
                print(f"Modelo ONNX salvo em: {new_onnx_path}")
            
            if os.path.exists('scaler.pkl'):
                new_scaler_path = OUT_DIR / f"scaler_{config_name}.pkl"
                os.rename('scaler.pkl', new_scaler_path)
                print(f"Scaler salvo em: {new_scaler_path}")
            
        except Exception as e:
            print(f"Erro na configuração {config_name}: {str(e)}")
            results[config_name] = {"error": str(e)}
            continue
    
    # Resumo final
    print(f"\n{'='*60}")
    print("RESUMO FINAL DOS RESULTADOS")
    print('='*60)
    
    if results:
        print(f"{'Configuração':<15} {'Accuracy':<10} {'F1-macro':<10} {'Tempo (ms)':<12}")
        print("-" * 55)
        
        for config_name, result in results.items():
            if 'error' in result:
                print(f"{config_name:<15} {'ERRO':<10} {'ERRO':<10} {'ERRO':<12}")
            else:
                acc = result.get('metrics', {}).get('accuracy', 0)
                f1 = result.get('metrics', {}).get('f1_macro', 0)
                time_ms = result.get('benchmark', {}).get('avg_time_ms', 0)
                
                print(f"{config_name:<15} {acc:<10.4f} {f1:<10.4f} {time_ms:<12.2f}")
        
        best_config = None
        best_f1 = 0
        
        for config_name, result in results.items():
            if 'error' not in result:
                f1 = result.get('metrics', {}).get('f1_macro', 0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_config = config_name
        
        if best_config:
            print(f"\nMELHOR CONFIGURAÇÃO: {best_config}")
            print(f"   F1-macro: {best_f1:.4f}")
            
            # Salva resumo em arquivo
            summary_path = OUT_DIR / "pipeline_summary.txt"
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write("RESUMO DO PIPELINE DE CLASSIFICAÇÃO\n")
                f.write("="*50 + "\n\n")
                f.write(f"Data/Hora: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Arquivo de entrada: {PATH_CSV}\n")
                f.write(f"Melhor configuração: {best_config}\n")
                f.write(f"Melhor F1-macro: {best_f1:.4f}\n\n")
                
                f.write("DETALHES POR CONFIGURAÇÃO:\n")
                f.write("-" * 30 + "\n")
                for config_name, result in results.items():
                    f.write(f"\n{config_name}:\n")
                    if 'error' in result:
                        f.write(f"  Erro: {result['error']}\n")
                    else:
                        metrics = result.get('metrics', {})
                        f.write(f"  Accuracy: {metrics.get('accuracy', 0):.4f}\n")
                        f.write(f"  F1-macro: {metrics.get('f1_macro', 0):.4f}\n")
                        f.write(f"  Baixa confiança: {metrics.get('low_confidence_count', 0)}\n")
                        
                        benchmark = result.get('benchmark', {})
                        f.write(f"  Tempo médio: {benchmark.get('avg_time_ms', 0):.2f} ms\n")
                        f.write(f"  FPS estimado: {benchmark.get('fps', 0):.1f}\n")
            
            print(f"Resumo salvo em: {summary_path}")
    
    else:
        print("Nenhum resultado válido obtido")
    
    print(f"\nPipeline finalizado! Arquivos salvos em: {OUT_DIR}")
    print("Processo concluído com sucesso!")
