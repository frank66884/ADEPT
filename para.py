"""ADEPT configuration, loaded through the Makefile and scripts/run.py.

Environment precedence: command line environment > dataset preset > .env > defaults.
RDG_DT sets the Euler step size; RDG_T optionally specifies terminal time.
"""
import os
from pathlib import Path


def flag(name, default=False):
    value = os.getenv(name, str(int(default))).lower()
    if value not in ('0', '1', 'false', 'true', 'no', 'yes'):
        raise ValueError(f'{name} must be a boolean, got {value!r}')
    return value in ('1', 'true', 'yes')


DATA_DIR = os.getenv('DATA_DIR', './data')
DATASET_DIR = os.getenv('DATASET_DIR', 'netflix_data')
DATASET_NAME = Path(DATASET_DIR).name
EXP_NAME = os.getenv('EXP_NAME', 'default') or 'default'
OUTPUT_DIR = os.getenv('OUTPUT_DIR', './outputs')
RUN_DIR = Path(OUTPUT_DIR) / DATASET_NAME / EXP_NAME
MODEL_STATES_DIR = str(RUN_DIR / 'model_states')
USE_ADAPTIVE_GRANULARITY = flag('USE_ADAPTIVE_GRANULARITY', True)
FIXED_K_MEAN = flag('FIXED_K_MEAN', False)
TOP_K = int(os.getenv('TOP_K', '50'))
TAG = 'adaptive' if USE_ADAPTIVE_GRANULARITY else ('mean' if FIXED_K_MEAN else str(TOP_K))
GRAPHS_DIR = str(RUN_DIR / f'graphs_{TAG}')
RETRIEVED_GRAPH_DIR = str(RUN_DIR / 'retrieved_graph')
RETRIEVED_PKL = str(Path(RETRIEVED_GRAPH_DIR) / f'items_retrieved_{TAG}.pkl')
RETRIEVED_NODES_PATH = str(Path(MODEL_STATES_DIR) / (
    'retrieved_nodes_adaptive.pth' if USE_ADAPTIVE_GRANULARITY
    else f'retrieved_nodes_{TAG}_all.pth'))
ADAPTIVE_K_MIN = int(os.getenv('ADAPTIVE_K_MIN', '50'))
ADAPTIVE_K_MAX = int(os.getenv('ADAPTIVE_K_MAX', '800' if DATASET_NAME == 'amazon' else '3000'))
ADAPTIVE_K_STEP = int(os.getenv('ADAPTIVE_K_STEP', '50'))
THETA = float(os.getenv('THETA', '0.7'))
SEED = int(os.getenv('SEED', '42'))
GNN_SEED = int(os.getenv('GNN_SEED', str(SEED)))
RETRIEVER_EPOCHS = int(os.getenv('RETRIEVER_EPOCHS', '30'))
RETRIEVER_LR = float(os.getenv('RETRIEVER_LR', '3e-4'))
RETRIEVER_ACCUM_STEPS = int(os.getenv('RETRIEVER_ACCUM_STEPS', '256'))
MAX_DISTANCE = int(os.getenv('MAX_DISTANCE', '15'))
GNN_EMB_DIM = int(os.getenv('GNN_EMB_DIM', '128' if DATASET_NAME == 'netflix_data' else '384'))
USE_DUAL_EVO = flag('USE_DUAL_EVO', True)
GNN_N_LAYERS = int(os.getenv('GNN_N_LAYERS', '2'))
GNN_LR = float(os.getenv('GNN_LR', '1e-3'))
GNN_WEIGHT_DECAY = float(os.getenv('GNN_WEIGHT_DECAY', '1e-2'))
GNN_EPOCHS = int(os.getenv('GNN_EPOCHS', '60' if DATASET_NAME == 'netflix_data' else '200'))
GNN_BATCH_SIZE = int(os.getenv('GNN_BATCH_SIZE', '256'))
GNN_NEG_SAMPLES = int(os.getenv('GNN_NEG_SAMPLES', '512'))
GNN_TRAIN_LAST_N_POSITIVES = int(os.getenv('GNN_TRAIN_LAST_N_POSITIVES', '8'))
GNN_SOFTMAX_TEMP = float(os.getenv('GNN_SOFTMAX_TEMP', '0.85'))
GNN_EDGE_DROPOUT = float(os.getenv('GNN_EDGE_DROPOUT', '0.6'))
GNN_PATIENCE = int(os.getenv('GNN_PATIENCE', '5'))
VAL_EVERY_N_EPOCHS = int(os.getenv('VAL_EVERY_N_EPOCHS', '1'))
GNN_RESUME = os.getenv('GNN_RESUME', '')
GNN_EVAL_K = [int(k) for k in os.getenv('GNN_EVAL_K', '10,20,50').split(',')]
GNN_CF_WEIGHT = float(os.getenv('GNN_CF_WEIGHT', {'netflix_data': '0.03', 'steam': '0.02', 'amazon': '0.17'}.get(DATASET_NAME, '0.0')))
GNN_SEM_WEIGHT = float(os.getenv('GNN_SEM_WEIGHT', {'netflix_data': '0.04', 'steam': '0.06', 'amazon': '0.13'}.get(DATASET_NAME, '0.0')))
RDG_STEPS = int(os.getenv('RDG_STEPS', '4'))
if RDG_STEPS < 1:
    raise ValueError('RDG_STEPS must be positive')
RDG_T = float(os.getenv('RDG_T', '2.0' if DATASET_NAME == 'netflix_data' else '8.0'))
RDG_DT = float(os.getenv('RDG_DT', str(RDG_T / RDG_STEPS)))
RDG_ALPHA_A_INIT = float(os.getenv('RDG_ALPHA_A_INIT', '0.0'))
RDG_ALPHA_B_INIT = float(os.getenv('RDG_ALPHA_B_INIT', '1.0'))
RDG_LAMBDA_CL = float(os.getenv('RDG_LAMBDA_CL', '1.0'))
RDG_LAMBDA_L2 = float(os.getenv('RDG_LAMBDA_L2', '1e-5'))
RDG_TAU = float(os.getenv('RDG_TAU', '0.2' if DATASET_NAME == 'netflix_data' else '0.1'))
GNN_COSINE_ETA_MIN = float(os.getenv('GNN_COSINE_ETA_MIN', '1e-5'))

if not (0 <= GNN_CF_WEIGHT and 0 <= GNN_SEM_WEIGHT and GNN_CF_WEIGHT + GNN_SEM_WEIGHT <= 1):
    raise ValueError('Fusion weights must be nonnegative and sum to at most one')
if not (1 <= ADAPTIVE_K_MIN <= ADAPTIVE_K_MAX and ADAPTIVE_K_STEP > 0 and 0 <= THETA <= 1):
    raise ValueError('Invalid adaptive granularity range or coverage threshold')
if not (RDG_STEPS > 0 and RDG_DT > 0 and RDG_TAU > 0 and GNN_SOFTMAX_TEMP > 0):
    raise ValueError('Evolution steps, step size and temperatures must be positive')
if not (0 <= GNN_EDGE_DROPOUT < 1):
    raise ValueError('GNN_EDGE_DROPOUT must be in [0, 1)')
if min(GNN_BATCH_SIZE, GNN_NEG_SAMPLES, GNN_EPOCHS, RETRIEVER_EPOCHS,
       RETRIEVER_ACCUM_STEPS, VAL_EVERY_N_EPOCHS, GNN_PATIENCE,
       GNN_TRAIN_LAST_N_POSITIVES, TOP_K, GNN_EMB_DIM, GNN_N_LAYERS, *GNN_EVAL_K) < 1:
    raise ValueError('Training counts, dimensions and ranking cutoffs must be positive')
