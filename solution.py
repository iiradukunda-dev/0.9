
# NFL Gaming ML GCI Competition //auther === iiradukunda-dev

import pandas as pd
import numpy as np

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

from scipy.stats import rankdata

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

TARGET = 'Drafted'
ID_COL = 'Id'

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

y = train[TARGET].copy()

full = pd.concat([train.drop(columns=[TARGET]), test], axis=0).reset_index(drop=True)


def add_engineered_features(df):
    df = df.copy()

    if {'Vertical_Jump', 'Broad_Jump'}.issubset(df.columns):
        df['Explosion_Index'] = df['Vertical_Jump'] * df['Broad_Jump']
        df['Jump_Ratio'] = df['Vertical_Jump'] / (df['Broad_Jump'] + 1e-6)
        df['Jump_Sum'] = df['Vertical_Jump'] + df['Broad_Jump']

    if {'Weight', 'Sprint_40yd'}.issubset(df.columns):
        df['Speed_Power'] = df['Weight'] / (df['Sprint_40yd'] + 1e-6)
        df['Power_Speed'] = df['Sprint_40yd'] / (df['Weight'] + 1e-6)

    if {'BMI', 'Sprint_40yd'}.issubset(df.columns):
        df['BMI_Speed'] = df['BMI'] / (df['Sprint_40yd'] + 1e-6)

    if {'Vertical_Jump', 'Broad_Jump', 'Bench_Press_Reps', 'Sprint_40yd'}.issubset(df.columns):
        df['Athleticism_Score'] = (
            df['Vertical_Jump'] + df['Broad_Jump'] + df['Bench_Press_Reps']
        ) / (df['Sprint_40yd'] + 1e-6)

    if {'Weight', 'BMI'}.issubset(df.columns):
        df['Weight_to_BMI'] = df['Weight'] / (df['BMI'] + 1e-6)

    if {'Weight', 'Bench_Press_Reps'}.issubset(df.columns):
        df['Strength_Index'] = df['Weight'] * df['Bench_Press_Reps']

    if 'Height' in df.columns and 'Weight' in df.columns:
        df['BMI_calc'] = df['Weight'] / ((df['Height'] / 100) ** 2 + 1e-6)

    return df

full = add_engineered_features(full)

cat_cols = [c for c in full.columns if full[c].dtype == 'object']

for col in cat_cols:
    full[col] = full[col].astype(str).fillna('missing')
    le = LabelEncoder()
    full[col] = le.fit_transform(full[col])
    full[f'{col}_count'] = full[col].map(full[col].value_counts())
    full[f'{col}_freq'] = full[col].map(full[col].value_counts(normalize=True))

if 'Position' in full.columns:
    numeric_cols = full.select_dtypes(include=np.number).columns.drop([ID_COL])
    for col in numeric_cols:
        mean = full.groupby('Position')[col].transform('mean')
        std = full.groupby('Position')[col].transform('std')
        full[f'{col}_pos_z'] = (full[col] - mean) / (std + 1e-6)

full = full.fillna(full.median())

train_processed = full.iloc[: len(train)].copy()
test_processed = full.iloc[len(train) :].copy()

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)

encoding_cols = [
    c for c in ['School', 'Position', 'Player_Type']
    if c in train.columns
]

for col in encoding_cols:
    train_encoded = np.zeros(len(train_processed), dtype=float)

    for tr_idx, va_idx in cv.split(train_processed, y):
        means = train.iloc[tr_idx].groupby(col)[TARGET].mean()
        train_encoded[va_idx] = (
            train.iloc[va_idx][col]
            .map(means)
            .fillna(y.mean())
        )

    global_means = train.groupby(col)[TARGET].mean()
    test_encoded = (
        test[col]
        .map(global_means)
        .fillna(y.mean())
    )

    train_processed[f'{col}_TE'] = train_encoded
    test_processed[f'{col}_TE'] = test_encoded

train_processed = train_processed.fillna(train_processed.median())
test_processed = test_processed.fillna(train_processed.median())

features = [c for c in train_processed.columns if c != ID_COL]

X = train_processed[features]
X_test = test_processed[features]

seeds = [42, 777, 2024]

oof_preds = {
    'cat': np.zeros(len(X), dtype=float),
    'lgb': np.zeros(len(X), dtype=float),
    'xgb': np.zeros(len(X), dtype=float),
    'et': np.zeros(len(X), dtype=float),
}

preds_test = {
    'cat': np.zeros(len(X_test), dtype=float),
    'lgb': np.zeros(len(X_test), dtype=float),
    'xgb': np.zeros(len(X_test), dtype=float),
    'et': np.zeros(len(X_test), dtype=float),
}

for seed in seeds:
    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y), start=1):
        X_train, X_valid = X.iloc[tr_idx], X.iloc[va_idx]
        y_train, y_valid = y.iloc[tr_idx], y.iloc[va_idx]

        cat_model = CatBoostClassifier(
            iterations=5000,
            learning_rate=0.03,
            depth=8,
            l2_leaf_reg=5,
            bagging_temperature=0.4,
            eval_metric='AUC',
            loss_function='Logloss',
            random_seed=seed,
            early_stopping_rounds=150,
            verbose=0,
        )
        cat_model.fit(
            X_train,
            y_train,
            eval_set=(X_valid, y_valid),
            use_best_model=True,
        )
        oof_preds['cat'][va_idx] += cat_model.predict_proba(X_valid)[:, 1] / len(seeds)
        preds_test['cat'] += cat_model.predict_proba(X_test)[:, 1] / (len(seeds) * cv.get_n_splits())

        lgb_model = LGBMClassifier(
            n_estimators=4000,
            learning_rate=0.02,
            num_leaves=64,
            subsample=0.85,
            colsample_bytree=0.75,
            random_state=seed,
            n_jobs=-1,
        )
        lgb_model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric='auc',
            early_stopping_rounds=150,
            verbose=False,
        )
        oof_preds['lgb'][va_idx] += lgb_model.predict_proba(X_valid)[:, 1] / len(seeds)
        preds_test['lgb'] += lgb_model.predict_proba(X_test)[:, 1] / (len(seeds) * cv.get_n_splits())

        xgb_model = XGBClassifier(
            n_estimators=4000,
            learning_rate=0.02,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.7,
            eval_metric='auc',
            use_label_encoder=False,
            tree_method='hist',
            random_state=seed,
            n_jobs=-1,
        )
        xgb_model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            early_stopping_rounds=150,
            verbose=False,
        )
        oof_preds['xgb'][va_idx] += xgb_model.predict_proba(X_valid)[:, 1] / len(seeds)
        preds_test['xgb'] += xgb_model.predict_proba(X_test)[:, 1] / (len(seeds) * cv.get_n_splits())

        et_model = ExtraTreesClassifier(
            n_estimators=800,
            max_depth=12,
            random_state=seed,
            n_jobs=-1,
        )
        et_model.fit(X_train, y_train)
        oof_preds['et'][va_idx] += et_model.predict_proba(X_valid)[:, 1] / len(seeds)
        preds_test['et'] += et_model.predict_proba(X_test)[:, 1] / (len(seeds) * cv.get_n_splits())

# Evaluate base models and build a second-level stack
meta_train = np.vstack([
    oof_preds['cat'],
    oof_preds['lgb'],
    oof_preds['xgb'],
    oof_preds['et'],
]).T
meta_test = np.vstack([
    preds_test['cat'],
    preds_test['lgb'],
    preds_test['xgb'],
    preds_test['et'],
]).T

print('cat_oof_auc:', roc_auc_score(y, oof_preds['cat']))
print('lgb_oof_auc:', roc_auc_score(y, oof_preds['lgb']))
print('xgb_oof_auc:', roc_auc_score(y, oof_preds['xgb']))
print('et_oof_auc:', roc_auc_score(y, oof_preds['et']))

meta_model = LogisticRegression(C=0.2, max_iter=2000)
meta_model.fit(meta_train, y)
stack_preds = meta_model.predict_proba(meta_test)[:, 1]
print('stack_oof_auc:', roc_auc_score(y, meta_model.predict_proba(meta_train)[:, 1]))

rank_ensemble = (
    rankdata(preds_test['cat']) +
    rankdata(preds_test['lgb']) +
    rankdata(preds_test['xgb']) +
    rankdata(preds_test['et'])
) / 4

final_predictions = (
    0.55 * stack_preds +
    0.30 * (rank_ensemble / rank_ensemble.max()) +
    0.15 * (rankdata(stack_preds) / len(stack_preds))
)

submission = pd.DataFrame({
    'Id': test[ID_COL],
    'Drafted': final_predictions,
})
submission.to_csv('submission.csv', index=False)

print(submission.head())
