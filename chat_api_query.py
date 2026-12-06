"""Generate user profiles with GPT-4o-mini and encode ada-002 semantic features."""
import argparse
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

import para as cfg
from data_utils import load_pickle, load_train_matrix, save_pickle


PROFILE_INSTRUCTION = "You are required to generate a user profile based on the interaction history below. Each movie includes a title, year, and genre. You will use this history to make reasonable inferences about the user's characteristics.\n"
PROFILE_FORMAT = """Please infer the user's information in the format below. Base your answers on the movie history and do not use 'unknown' as a response. You must infer from the patterns and information given.
Final output format:
{
  'summary': interaction history summary,
  'age': user's likely age,
  'gender': user's likely gender,
  'liked genre': user's likely liked genre,
  'disliked genre': user's likely disliked genre,
  'liked directors': user's likely liked directors,
  'country': user's likely country,
  'language': user's likely language,
  'explanation': why you made such guesses based on the history
}
"""


def construct_prompting(item_attribute, item_list, domain='movies'):
    history = 'User history:\n'
    for item in item_list:
        row = item_attribute.iloc[int(item)]
        history += f"[{item}] {row.get('year', '')}, {row['title']}\n"
    if domain == 'movies':
        return PROFILE_INSTRUCTION + history + PROFILE_FORMAT
    return (f'Generate a user preference profile from this training interaction history in the {domain} domain. '
            'Summarize observed preferences and likely interests.\n' + history)


def api_request(endpoint, payload, retries=3):
    key = os.getenv('OPENAI_API_KEY', '').strip()
    if not key or key == 'your_api_key_here':
        raise ValueError('Set OPENAI_API_KEY to run augmentation')
    base = os.getenv('OPENAI_API_BASE', 'https://api.openai.com/v1').rstrip('/')
    if base.endswith('/chat/completions'):
        base = base[:-len('/chat/completions')]
    for attempt in range(retries):
        try:
            response = requests.post(f'{base}/{endpoint}', json=payload,
                                     headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}, timeout=120)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            # Do not print headers, credentials or provider response bodies.
            if attempt == retries - 1:
                raise RuntimeError(f'{endpoint} failed after {retries} attempts; check endpoint/access') from None
            time.sleep(2 ** (attempt + 1))


def embed_texts(texts, batch_size):
    arrays = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        result = api_request('embeddings', {'model': 'text-embedding-ada-002', 'input': batch})
        rows = sorted(result['data'], key=lambda row: row['index'])
        if [r['index'] for r in rows] != list(range(len(batch))):
            raise ValueError('Embedding endpoint returned missing or duplicate batch indices')
        arrays.extend(row['embedding'] for row in rows)
    array = np.asarray(arrays, dtype=np.float32)
    if array.shape != (len(texts), 1536) or not np.isfinite(array).all():
        raise ValueError('arXiv features require finite ada-002 embeddings of dimension 1536')
    return array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['profiles', 'embeddings', 'all'], default='all')
    parser.add_argument('--metadata', type=Path, help='CSV with header, contiguous item_index and title columns')
    domain = {'steam': 'games', 'amazon': 'books'}.get(cfg.DATASET_NAME, 'movies')
    parser.add_argument('--domain', choices=['movies', 'games', 'books'], default=domain)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    base = Path(cfg.DATA_DIR) / cfg.DATASET_DIR
    matrix = load_train_matrix(base)
    metadata = pd.read_csv(args.metadata or base / 'item_attribute.csv').fillna('')
    if not {'item_index', 'title'} <= set(metadata.columns):
        raise ValueError('Metadata CSV requires item_index and title column headers')
    metadata = metadata.sort_values('item_index').reset_index(drop=True)
    if metadata['item_index'].tolist() != list(range(matrix.shape[1])):
        raise ValueError('Metadata must contain every contiguous matrix item index exactly once')
    if args.dry_run:
        print(f'{matrix.shape[0]} users, {matrix.shape[1]} items; domain={args.domain}; stage={args.stage}; no API calls')
        if matrix[0].nnz:
            print(construct_prompting(metadata, matrix[0].indices, args.domain))
        return
    profile_path = base / 'augmented_user_profiling_dict'
    profiles = load_pickle(profile_path) if profile_path.exists() else {}
    profiles = {int(u): text for u, text in profiles.items()}
    if args.stage in ('profiles', 'all'):
        for uid in range(matrix.shape[0]):
            if profiles.get(uid):
                continue
            items = matrix[uid].indices
            if len(items):
                prompt = construct_prompting(metadata, items, args.domain)
                result = api_request('chat/completions', {'model': 'gpt-4o-mini',
                    'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0.7})
                profiles[uid] = result['choices'][0]['message']['content']
                if not isinstance(profiles[uid], str) or not profiles[uid].strip():
                    raise ValueError(f'Profile response for user {uid} is empty; rerun to retry')
            else:
                profiles[uid] = 'No observed training interactions.'
            save_pickle(profiles, profile_path)
            time.sleep(float(os.getenv('REQUEST_DELAY', '1.0')))
    if args.stage in ('embeddings', 'all'):
        if any(not profiles.get(u) for u in range(matrix.shape[0])):
            raise ValueError('Missing profiles; run --stage profiles first')
        path = base / 'augmented_user_init_embedding_final'
        if not path.exists():
            save_pickle(embed_texts([profiles[u] for u in range(matrix.shape[0])], args.batch_size), path)
        path = base / 'augmented_total_embed_dict'
        if not path.exists():
            attrs = {}
            for column in metadata.columns:
                if column != 'item_index':
                    attrs[column] = embed_texts([f'{column}: {value}' for value in metadata[column]], args.batch_size)
            save_pickle(attrs, path)
    print('Augmentation complete. Existing embedding files were retained.')


if __name__ == '__main__':
    main()
