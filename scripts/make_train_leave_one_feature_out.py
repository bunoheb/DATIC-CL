"""Generate five DATIC-CL leave-one-visual-feature-out training CSVs.

Run in the same project environment and working directory as
make_train_original_weight.py. Requires original raw feature files and
64k train split. Fails closed if reconstructed full score does not match
an existing original-weight reference CSV.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

TRAIN_CSV = Path('data/splits/train.csv')
REFERENCE_CANDIDATES = [Path('data/splits/train_original_weight.csv'), Path('data/train_original_weight.csv')]
OUTPUT_DIR = Path('data/splits')
FEATURE_COLS = ['edge_count', 'hog_mean', 'glcm_contrast', 'glcm_homogeneity', 'img_cos_sim']
FEATURE_NAMES = ['EC', 'HM', 'GC', 'GH', 'ICS']
ORIGINAL_WEIGHTS = np.array([5.45181307e-04, 7.04235147e-02, 8.65753411e-03, 7.55394259e-01, 1.64979511e-01], dtype=np.float64)
ALPHA_MIX = 0.5


def load_raw_features():
    for p in (Path('data/combined_features_with_cosine.csv'), Path('combined_features_with_cosine.csv')):
        if p.exists():
            df = pd.read_csv(p)
            if 'cosine_similarity' in df and 'img_cos_sim' not in df:
                df = df.rename(columns={'cosine_similarity': 'img_cos_sim'})
            return df
    t = next((p for p in [Path('data/new_textual_image_features.csv'), Path('new_textual_image_features.csv')] if p.exists()), None)
    c = next((p for p in [Path('data/new_img_embeddings_with_cosine.csv'), Path('new_img_embeddings_with_cosine.csv')] if p.exists()), None)
    if t is None or c is None:
        raise FileNotFoundError('Missing raw features. Provide combined_features_with_cosine.csv or BOTH new_textual_image_features.csv and new_img_embeddings_with_cosine.csv.')
    tdf, cdf = pd.read_csv(t), pd.read_csv(c)
    if 'cosine_similarity' in cdf and 'img_cos_sim' not in cdf:
        cdf = cdf.rename(columns={'cosine_similarity': 'img_cos_sim'})
    return tdf[['path', 'label', *FEATURE_COLS[:4]]].merge(cdf[['path', 'img_cos_sim']], on='path', how='left', validate='one_to_one')


def score_from_weights(X_z, weights):
    # Identical scoring transform as make_train_original_weight.py.
    values = X_z @ weights
    return MinMaxScaler().fit_transform(values.reshape(-1, 1)).ravel()


def main():
    train = pd.read_csv(TRAIN_CSV)
    features = load_raw_features()
    required_train = {'newpath_jpg', 'label', 'pre_loss'}
    required_features = {'path', 'label', *FEATURE_COLS}
    if required_train - set(train) or required_features - set(features):
        raise ValueError(f'Missing train columns: {required_train-set(train)}; feature columns: {required_features-set(features)}')
    if len(train) != 64000:
        raise ValueError(f'Expected 64,000 train rows, got {len(train)}')
    train['_filename'] = train['newpath_jpg'].astype(str).map(os.path.basename)
    features['_filename'] = features['path'].astype(str).map(os.path.basename)
    if not train['_filename'].is_unique or not features['_filename'].is_unique:
        raise ValueError('Duplicate basename; cannot safely align')
    lookup = features.set_index('_filename')
    missing = set(train['_filename']) - set(lookup.index)
    if missing:
        raise ValueError(f'{len(missing)} training images missing in feature table')
    aligned = lookup.loc[train['_filename']].reset_index()
    if not np.array_equal(train['label'].to_numpy(), aligned['label'].to_numpy()):
        raise ValueError('Label mismatch after feature alignment')
    X = aligned[FEATURE_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all() or not np.isfinite(train['pre_loss'].to_numpy(dtype=float)).all():
        raise ValueError('Missing or nonfinite features/pre_loss')
    X_z = StandardScaler().fit_transform(X)
    base_score = score_from_weights(X_z, ORIGINAL_WEIGHTS)
    loss_rank = train['pre_loss'].rank(pct=True, method='average').to_numpy()
    base_difficulty = ALPHA_MIX * pd.Series(base_score).rank(pct=True, method='average').to_numpy() + (1 - ALPHA_MIX) * loss_rank

    reference = next((p for p in REFERENCE_CANDIDATES if p.exists()), None)
    if reference is None:
        raise FileNotFoundError(f'Original-weight reference missing; expected one of {[str(p) for p in REFERENCE_CANDIDATES]}. Confirm baseline before generating ablations.')
    ref = pd.read_csv(reference)
    if len(ref) != len(train) or not np.array_equal(ref['newpath_jpg'].astype(str).to_numpy(), train['newpath_jpg'].astype(str).to_numpy()):
        raise ValueError('Original reference path/order differs from train.csv')
    if not np.allclose(ref['score'].to_numpy(dtype=float), base_score, atol=1e-8, rtol=0):
        raise ValueError(f'Baseline reconstruction DOES NOT MATCH original score; max abs diff={np.max(np.abs(ref["score"].to_numpy(dtype=float)-base_score)):.8g}. Stop; inspect provenance.')
    if not np.allclose(ref['difficulty'].to_numpy(dtype=float), base_difficulty, atol=1e-8, rtol=0):
        raise ValueError('Baseline reconstruction DOES NOT MATCH original difficulty; stop.')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_template = train.drop(columns=['_filename']).copy()
    for feature_name, i in zip(FEATURE_NAMES, range(5)):
        w = ORIGINAL_WEIGHTS.copy()
        w[i] = 0.0  # No weight re-optimization; other weights unchanged.
        score = score_from_weights(X_z, w)
        difficulty = ALPHA_MIX * pd.Series(score).rank(pct=True, method='average').to_numpy() + (1 - ALPHA_MIX) * loss_rank
        out = out_template.copy()
        out['score'] = score
        out['difficulty'] = difficulty
        dest = OUTPUT_DIR / f'train_no_{feature_name.lower()}.csv'
        out.to_csv(dest, index=False)
        reread = pd.read_csv(dest)
        assert len(reread) == 64000 and reread['newpath_jpg'].equals(out_template['newpath_jpg'])
        assert np.allclose(reread['pre_loss'], out_template['pre_loss'], atol=1e-12, rtol=0)
        assert np.allclose(reread['difficulty'], difficulty, atol=1e-12, rtol=0)
        print(f'{feature_name:3s} | removed {FEATURE_COLS[i]:20s} | {dest} | {len(out):,} rows | score range {min(score):.6f}..{max(score):.6f}')
    print('COMPLETE: 5 verified ablation CSVs; full Original reproduction matched.')

if __name__ == '__main__':
    main()
