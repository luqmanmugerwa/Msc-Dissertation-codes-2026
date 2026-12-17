# ============================================================
# LOAD DATA
# FEATURE ENGINEERING
# 
# TEMPORALLY VALID STACKED ENSEMBLE PIPELINE
# Base learners: LR + RF + ANN + XGBoost
# Meta learner: LightGBM
#
# Development:
#   2021 -> 2022
#   2021-2022 -> 2023
#
# Validation:
#   Train through 2023 -> validate 2024
#
# Final:
#   Temporal OOF through 2024
#   Refit base learners on 2021-2024
#   Test once on 2025
# ============================================================

import numpy as np
import pandas as pd
import warnings
from dateutil.relativedelta import relativedelta
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from scipy.stats import norm
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


import pandas as pd
import numpy as np

import datetime
import re
import os
import seaborn as sns              #visualisation
sns.set(color_codes=True)
import matplotlib.pyplot as plt   #visualisation


from pandas import DataFrame
import pandas as pd
from dateutil.relativedelta import relativedelta
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import (
FunctionTransformer,
OneHotEncoder,
RobustScaler
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
roc_auc_score,
average_precision_score,
precision_score,
recall_score,
f1_score,
brier_score_loss,
log_loss,
precision_recall_curve
)

from imblearn.over_sampling import RandomOverSampler

from scipy.stats import uniform, randint

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
N_ITER_BASE = 20
N_ITER_META = 20




# 1. DATA LOADING AND FEATURE ENGINEERING
# ============================================================

df_r=pd.read_excel('AB_data_extracted_03_10_2026.xlsx')
#AB_Pred_df.h

# converting date columns to datetime format
df_r['BIRTH_DATE'] = pd.to_datetime(df_r['BIRTH_DATE'], errors='coerce')
df_r['DATE_55'] = pd.to_datetime(df_r['DATE_55'], errors='coerce')
df_r['FIRST_CON'] = pd.to_datetime(df_r['FIRST_CON'], errors='coerce')
df_r['LAST_CON'] = pd.to_datetime(df_r['LAST_CON'], errors='coerce')
df_r['MAX_PAID_DATE'] = pd.to_datetime(df_r['MAX_PAID_DATE'], errors='coerce')
df_r['MIN_PAID_DATE'] = pd.to_datetime(df_r['MIN_PAID_DATE'], errors='coerce')
df_r['FIRST_CON'] = pd.to_datetime(df_r['FIRST_CON'], errors='coerce')
df_r['LAST_CON'] = pd.to_datetime(df_r['LAST_CON'], errors='coerce')
df_r['MAX_PAID_DATE'] = pd.to_datetime(df_r['MAX_PAID_DATE'], errors='coerce')
df_r['MIN_PAID_DATE'] = pd.to_datetime(df_r['MIN_PAID_DATE'], errors='coerce')
df_r['DATE_55'] = pd.to_datetime(df_r['DATE_55'], errors='coerce')


# ----------------------------------------------------------------
# excluding members not be used in the model training and validation
#-----------------------------------------------------------------

# a) excluding members who registered after 55

df_r['AGE_REG']=(df_r['REG_DATE']-df_r['BIRTH_DATE'])/365.25


df_r=df_r[df_r['AGE_REG']<55]
#df_r=df_r[df_r['']]

# b) excluding members with no contributions by age 55 
  # members with no contribution are removed 
df_r=df_r[df_r['NO_OF_CONTR']>0]

# c) excluding fully paid members before age 55

# removing all fully paid members before age 55 : paid : EE , EG , WB , SB , IB
df_r=df_r[df_r['FULLY_PAID_DATE'].isna()]


#------------------------------------------------
# FEATURE ENGINEERING 
# ------------------------------------------------


# 1) computing duration of saving at age 55 

# Saving duration in months 
df_r['SAVING_DUR_MTHS'] = (df_r['LAST_CON'].dt.year - df_r['FIRST_CON'].dt.year) * 12 + (df_r['LAST_CON'].dt.month - df_r['FIRST_CON'].dt.month)

# saving duration in years 
df_r['SAVING_DUR'] = df_r['SAVING_DUR_MTHS']/12

#  2) Active at 55
# if a member had a contribution with in 12 months to his 55th birth day 

# --- compute whole-month difference using relativedelta ---
def months_between(r):
    rd = relativedelta(r.DATE_55, r.LAST_CON)
    return rd.years * 12 + rd.months

df_r["MTH_LAST_TO_55"] = df_r.apply(months_between, axis=1)

# to get if the member was active or dormant by the time he/she was reached age 55 
# active is when one has a contribution with 12 months before his/her 55th birth day , else is dormant
# --- create the status column ---
df_r["ACTIVE_55"] = df_r["MTH_LAST_TO_55"].apply(lambda m: "1" if m <= 14 else "0")



# 3) Consistency
# In this we compute the months a member is meant to have if he never misses any month contribution since his/her first contribution
# --- compute whole-month difference using relativedelta ---
def months_between2(r):
    rd = relativedelta(r.LAST_CON,r.FIRST_CON)
    return rd.years * 12 + rd.months+1

df_r["EXPECTED_MTHS"] = df_r.apply(months_between2, axis=1)

# consistency is a ratio of actual contributions months made to expected 
# --- create the status column ---
df_r["CONSISTENCY"] =round(df_r["NO_OF_CONTR"] / df_r["EXPECTED_MTHS"],3)



# 4) Ratio of total_interest_to_contribution

# A ratio of interest earned to contributions made , (contributions != 0 )


df_r['INTRS_CONTR_RATIO']=df_r['TOT_INTR']/df_r['TOT_CONTR']

# Calculating Average_Net_Gain_per_year

# 5) a ratio of the absolute difference between contributions and interest to years_saved

df_r['AVG_NET_GAIN_PER_YR']=abs(df_r['TOT_INTR']-df_r['TOT_CONTR'])/df_r['SAVING_DUR']


# 6) Anualized return on investiment 

        # AROI = (total_bal/contributions)^(1/years_contributed)


df_r['A_ROI']=((df_r['TOT_CREDIT']/df_r['TOT_CONTR']))**(1/np.ceil(df_r['SAVING_DUR']))-1

#np.ceil(df['your_column'])
#np.ceil(df_r['SAVING_DUR'])
#round((df_r['SAVING_DUR'],0)

# 7) compounding annual growth rate : CAGR = (final_value/initial_value)^(1/years)-1
df_r['CAGR'] = ((df_r['LATEST_SALARY']/df_r['FIRST_SALARY']))**(1/np.ceil(df_r['SAVING_DUR']))-1


# 8) Mid term payment status 
# a binary comparison if a member has been paid MTA or not , 1 for paid 0 otherwise
def mta_pay_status(row):
    if pd.isna(row["MTA_PAID_AMOUNT"]):
        return '0'
    else :
        return '1'

df_r["MTA_PAY_STATUS"] = df_r.apply(mta_pay_status, axis=1)


# 9) Balance bands 

# balances (Ug shillings) were on so large a range and were put on discrete range (0-1M ,1-10M , 10-100M , 100-200M , 200-500M , 500M-1B , 1B+) 
def balance_range(row):
    if (row['TOT_CREDIT']<1000000):
        return '0-1M'
    elif (row['TOT_CREDIT']>=1000000) & (row['TOT_CREDIT']<10000000):
        return '1-10M'
    elif (row['TOT_CREDIT']>=10000000) & (row['TOT_CREDIT']<100000000):
        return '10-100M'
    elif (row['TOT_CREDIT']>=100000000) & (row['TOT_CREDIT']<200000000):
        return '100M-200M'
    elif (row['TOT_CREDIT']>=200000000) & (row['TOT_CREDIT']<500000000):
        return '200M-500M'
    elif (row['TOT_CREDIT']>=500000000) & (row['TOT_CREDIT']<1000000000):
        return '500M-1B'
    else :
        return '1B+'
df_r["BAL_BAND"] = df_r.apply(balance_range, axis=1)    


# 10) Contributions Ranges 
#The number of standard contributions actually on statement 
# The number of contributions varied largely , so these were put in discrete bins 
def No_contr_band(row):
    if (row['NO_OF_CONTR']<=12):
        return '1-12'
    elif (row['NO_OF_CONTR']>10) & (row['NO_OF_CONTR']<=24):
        return '13-24'
    elif (row['NO_OF_CONTR']>20) & (row['NO_OF_CONTR']<=60):
        return '25-60'
    elif (row['NO_OF_CONTR']>50) & (row['NO_OF_CONTR']<=120):
        return '61-120'
    elif (row['NO_OF_CONTR']>100) & (row['NO_OF_CONTR']<=240):
        return '121-240'
    else :
        return '240+'
df_r["CONTR_RANGE"] = df_r.apply(No_contr_band, axis=1)


# 11 ) The target variable : 
# Here with the checking if a member had been paid his/her AB before his 56th birth_date
# --- define the function ---
def ab_within_1yr(row):
    if pd.isna(row["AB_PAID_DATE"]):
        return 0
    diff = (row["AB_PAID_DATE"] - row["DATE_55"]).days / 365.25  # years (approx)
    return '1' if diff <= 1 else '0'

df_r["AB_1_YR"] = df_r.apply(ab_within_1yr, axis=1)


# 12)  member has a voluntary_contribution_or_not  
# : a 1 for yes and 0 for otherwise-
def vol_contr(row):
    if row['NO_OF_VOL']==0:
        return '0'
    else :
        return '1'

df_r["EVER_MADE_VOL"] = df_r.apply(vol_contr, axis=1)


# selecting the features relevant for the model : 

# some features in the original extract are going in to model : gender , contact_availability , no_of_employers , sector
# Member_ID is an identifier , shall be dropped when inputting in to the model
# Year 55 is for the time splitting , not a feature 
# Month 55 is also to be left out , not a necessary feature for model training 
# AB_1_YR is a binary for the output (1 or 0)

# the final dataset is as follows :
# NB : MEMBER_ID and MONTH_55 shall not be part of the predictors


dfe=df_r[['MEMBER_ID','YEAR_55','MONTH_55','AGE_REG','NO_OF_DEPENDANTS','GENDER','CONTACT_AVAILABILITY','NO_EMPLOYERS',
          'BAL_BAND','CONTR_RANGE','MTA_PAY_STATUS', 'EVER_MADE_VOL','SAVING_DUR','STATUS_55','CAGR','CONSISTENCY','AVG_NET_GAIN_PER_YR',
          'INTRS_CONTR_RATIO','A_ROI','Sector','AB_1_YR']]

# 

df = dfe.copy()

TARGET = "AB_1_YR"
YEAR_COL = "YEAR_55"

# Target and year formatting
df[TARGET] = df[TARGET].astype(int)
df[YEAR_COL] = df[YEAR_COL].astype(int)

# Remove member identifier from predictors
if "MEMBER_ID" in df.columns:
	df = df.drop(columns=["MEMBER_ID","MONTH_55"])


# ============================================================
# 2. TEMPORAL SPLIT
# ============================================================


all_features = [c for c in df.columns if c != TARGET]
features = [c for c in all_features if c != YEAR_COL]

dev_df = df[df[YEAR_COL] <= 2023].reset_index(drop=True)
val_df = df[df[YEAR_COL] == 2024].reset_index(drop=True)
test_df = df[df[YEAR_COL] == 2025].reset_index(drop=True)

print("Development <=2023:", len(dev_df))
print("Validation 2024:", len(val_df))
print("Test 2025:", len(test_df))

X_dev = dev_df[features].copy()
y_dev = dev_df[TARGET].copy()

X_val = val_df[features].copy()
y_val = val_df[TARGET].copy()

X_test = test_df[features].copy()
y_test = test_df[TARGET].copy()


# ============================================================
# 3. IDENTIFY NUMERICAL AND CATEGORICAL PREDICTORS
# ============================================================

cat_cols = [
c for c in features
if (
pd.api.types.is_categorical_dtype(df[c])
or df[c].dtype == object
)
]

num_cols = [c for c in features if c not in cat_cols]

print("\nCategorical predictors:")
print(cat_cols)

print("\nNumerical predictors:")
print(num_cols)


# ============================================================
# 4. DEFINE TRANSFORMATIONS
# ============================================================

log_only = [
"NO_EMPLOYERS",
"NO_OF_DEPENDANTS"
]

log_and_scale = [
"AVG_NET_GAIN_PER_YR",
"INTRS_CONTR_RATIO",
"A_ROI"
]

# Check that log1p is mathematically valid
for col in log_only + log_and_scale:
if col in df.columns:
if (df.loc[df[YEAR_COL] <= 2024, col] <= -1).any():
raise ValueError(
f"{col} contains values <= -1. "
"np.log1p cannot be used safely."
)

remaining_num = [
c for c in num_cols
if c not in log_only + log_and_scale
]

log1p_transform = FunctionTransformer(
np.log1p,
validate=False
)


# ============================================================
# 5. MODEL-SPECIFIC PREPROCESSORS
# ============================================================

# ------------------------------------------------------------
# LR / ANN:
#   - log transformations where specified
#   - robust scaling
#   - one-hot encoding for nominal categorical predictors
# ------------------------------------------------------------

linear_num_transformers = []

if log_only:
linear_num_transformers.append(
(
"log_only",
Pipeline([
("log", log1p_transform),
("scale", RobustScaler())
]),
log_only
)
)

if log_and_scale:
linear_num_transformers.append(
(
"log_scale",
Pipeline([
("log", log1p_transform),
("scale", RobustScaler())
]),
log_and_scale
)
)

if remaining_num:
linear_num_transformers.append(
(
"remaining_scale",
Pipeline([
("scale", RobustScaler())
]),
remaining_num
)
)

linear_preprocessor = ColumnTransformer(
transformers=linear_num_transformers + [
(
"categorical",
OneHotEncoder(
handle_unknown="ignore",
sparse_output=False
),
cat_cols
)
],
remainder="drop"
)


# ------------------------------------------------------------
# RF / XGBoost:
# Scaling is unnecessary for tree models.
# We retain the log transformations and use one-hot encoding.
# ------------------------------------------------------------

tree_num_transformers = []

if log_only:
tree_num_transformers.append(
(
"log_only",
Pipeline([
("log", log1p_transform)
]),
log_only
)
)

if log_and_scale:
tree_num_transformers.append(
(
"log_only_2",
Pipeline([
("log", log1p_transform)
]),
log_and_scale
)
)

if remaining_num:
tree_num_transformers.append(
(
"remaining",
"passthrough",
remaining_num
)
)

tree_preprocessor = ColumnTransformer(
transformers=tree_num_transformers + [
(
"categorical",
OneHotEncoder(
handle_unknown="ignore",
sparse_output=False
),
cat_cols
)
],
remainder="drop"
)


# ============================================================
# 6. HYPERPARAMETER DISTRIBUTIONS
# ============================================================

param_grid_lr = {
	"C": uniform(loc=0.01, scale=10),
	"solver": ["liblinear", "lbfgs"]
}

param_grid_rf = {
	"n_estimators": randint(200, 800),
	"max_depth": randint(8, 25),
	"min_samples_split": randint(2, 10),
	"min_samples_leaf": randint(1, 8)
}

param_grid_ann = {
	"hidden_layer_sizes": [
	(100,),
	(128, 64),
	(64, 32, 16),
	(256, 128)
	],
	"learning_rate_init": uniform(1e-4, 1e-2),
	"alpha": uniform(1e-5, 1e-3),
	"max_iter": randint(300, 700)
}

param_grid_xgb = {
	"n_estimators": randint(100, 400),
	"learning_rate": uniform(0.01, 0.15),
	"max_depth": randint(3, 7),
	"subsample": uniform(0.6, 0.4),
	"colsample_bytree": uniform(0.6, 0.4),
	"gamma": uniform(0, 0.5),
	"reg_alpha": uniform(0, 0.5),
	"reg_lambda": uniform(0.5, 1.5)
}

param_grid_meta = {
	"n_estimators": randint(100, 250),
	"learning_rate": uniform(0.03, 0.15),
	"max_depth": randint(2, 5),
	"reg_alpha": uniform(0, 0.5),
	"reg_lambda": uniform(0.5, 1.5)
}


# ============================================================
# 7. MODEL FACTORY
# ============================================================

def build_model(model_name, params, y_training=None):

if model_name == "LR":
return LogisticRegression(
**params,
class_weight="balanced",
random_state=RANDOM_STATE,
max_iter=1000
)

elif model_name == "RF":
return RandomForestClassifier(
**params,
class_weight="balanced",
n_jobs=-1,
random_state=RANDOM_STATE
)

elif model_name == "ANN":
return MLPClassifier(
**params,
batch_size=256,
random_state=RANDOM_STATE,
early_stopping=True,
validation_fraction=0.1
)

elif model_name == "XGB":

# Training-fold specific class weight
n_pos = np.sum(np.asarray(y_training) == 1)
n_neg = np.sum(np.asarray(y_training) == 0)

scale_pos_weight = (
n_neg / n_pos
if n_pos > 0
else 1.0
)

return XGBClassifier(
**params,
scale_pos_weight=scale_pos_weight,
eval_metric="logloss",
n_jobs=-1,
random_state=RANDOM_STATE
)

else:
raise ValueError(f"Unknown model: {model_name}")


# ============================================================
# 8. PREPROCESSOR FACTORY
# ============================================================

def get_preprocessor(model_name):

if model_name in ["LR", "ANN"]:
return clone(linear_preprocessor)

elif model_name in ["RF", "XGB"]:
return clone(tree_preprocessor)

else:
raise ValueError(model_name)


# ============================================================
# 9. FIT MODEL ON ONE TEMPORAL TRAINING FOLD
# ============================================================

def fit_model(
model_name,
params,
X_train,
y_train
):

preprocessor = get_preprocessor(model_name)

X_train_p = preprocessor.fit_transform(X_train)

model = build_model(
model_name,
params,
y_training=y_train
)

# --------------------------------------------------------
# ANN imbalance treatment:
# Random oversampling duplicates genuine minority records.
# It does NOT manufacture fractional categorical states.
# --------------------------------------------------------
if model_name == "ANN":

ros = RandomOverSampler(
random_state=RANDOM_STATE
)

X_train_fit, y_train_fit = ros.fit_resample(
X_train_p,
y_train
)

else:
X_train_fit = X_train_p
y_train_fit = y_train

model.fit(
X_train_fit,
y_train_fit
)

return preprocessor, model


# ============================================================
# 10. PREDICTION HELPER
# ============================================================

def predict_probability(
fitted_preprocessor,
fitted_model,
X_new
):

X_new_p = fitted_preprocessor.transform(X_new)

return fitted_model.predict_proba(X_new_p)[:, 1]


# ============================================================
# 11. EXPANDING-WINDOW TEMPORAL FOLDS
# ============================================================

def temporal_splits(data):

years = sorted(
data[YEAR_COL].unique().tolist()
)

splits = []

for k in range(1, len(years)):

train_years = years[:k]
validation_year = years[k]

train_index = data[
data[YEAR_COL].isin(train_years)
].index

validation_index = data[
data[YEAR_COL] == validation_year
].index

splits.append(
(
train_years,
validation_year,
train_index,
validation_index
)
)

return splits


# ============================================================
# 12. TEMPORAL HYPERPARAMETER TUNING
# ============================================================

def temporal_parameter_search(
model_name,
param_distributions,
data,
n_iter=20
):

candidates = list(
ParameterSampler(
param_distributions,
n_iter=n_iter,
random_state=RANDOM_STATE
)
)

results = []

splits = temporal_splits(data)

for candidate_no, params in enumerate(
candidates,
start=1
):

fold_scores = []

for (
train_years,
validation_year,
train_idx,
validation_idx
) in splits:

X_tr = data.loc[
train_idx,
features
].copy()

y_tr = data.loc[
train_idx,
TARGET
].copy()

X_vl = data.loc[
validation_idx,
features
].copy()

y_vl = data.loc[
validation_idx,
TARGET
].copy()

preprocessor, model = fit_model(
model_name,
params,
X_tr,
y_tr
)

probs = predict_probability(
preprocessor,
model,
X_vl
)

ap = average_precision_score(
y_vl,
probs
)

fold_scores.append(ap)

mean_ap = np.mean(fold_scores)

results.append({
	"params": params,
	"mean_AP": mean_ap,
	"fold_AP": fold_scores
})

results = sorted(
results,
key=lambda x: x["mean_AP"],
reverse=True
)

return results[0], results


# ============================================================
# 13. TUNE BASE MODELS USING ONLY <= 2023
# ============================================================

print("\nTuning LR...")
best_lr, lr_search = temporal_parameter_search(
"LR",
param_grid_lr,
dev_df,
N_ITER_BASE
)

print("Best LR:", best_lr)


print("\nTuning RF...")
best_rf, rf_search = temporal_parameter_search(
"RF",
param_grid_rf,
dev_df,
N_ITER_BASE
)

print("Best RF:", best_rf)


print("\nTuning ANN...")
best_ann, ann_search = temporal_parameter_search(
"ANN",
param_grid_ann,
dev_df,
N_ITER_BASE
)

print("Best ANN:", best_ann)


print("\nTuning XGB...")
best_xgb, xgb_search = temporal_parameter_search(
"XGB",
param_grid_xgb,
dev_df,
N_ITER_BASE
)

print("Best XGB:", best_xgb)


BEST_PARAMS = {
	"LR": best_lr["params"],
	"RF": best_rf["params"],
	"ANN": best_ann["params"],
	"XGB": best_xgb["params"]
}


# ============================================================
# 14. GENERATE TEMPORAL OOF PREDICTIONS
# ============================================================

BASE_NAMES = ["LR", "RF", "XGB", "ANN"]


def generate_temporal_oof(
data,
model_params
):

rows = []

splits = temporal_splits(data)

for (
train_years,
validation_year,
train_idx,
validation_idx
) in splits:

X_tr = data.loc[
train_idx,
features
].copy()

y_tr = data.loc[
train_idx,
TARGET
].copy()

X_vl = data.loc[
validation_idx,
features
].copy()

y_vl = data.loc[
validation_idx,
TARGET
].copy()

fold_predictions = {}

for model_name in BASE_NAMES:

preprocessor, model = fit_model(
model_name,
model_params[model_name],
X_tr,
y_tr
)

probs = predict_probability(
preprocessor,
model,
X_vl
)

fold_predictions[
model_name
] = probs

fold_df = pd.DataFrame(
fold_predictions
)

fold_df["y"] = y_vl.to_numpy()
fold_df["YEAR"] = validation_year

rows.append(fold_df)

return pd.concat(
rows,
ignore_index=True
)


# OOF for 2022 and 2023
oof_dev = generate_temporal_oof(
dev_df,
BEST_PARAMS
)

print("\nOOF dataset:")
print(oof_dev.groupby("YEAR")["y"].agg(["count", "mean"]))


# ============================================================
# 15. TEMPORAL META-LEARNER TUNING
# ============================================================

# Use 2022 meta predictions to train;
# evaluate candidate meta parameters on 2023.

meta_train = oof_dev[
oof_dev["YEAR"] == 2022
].copy()

meta_valid = oof_dev[
oof_dev["YEAR"] == 2023
].copy()

META_FEATURES = BASE_NAMES

meta_candidates = list(
ParameterSampler(
param_grid_meta,
n_iter=N_ITER_META,
random_state=RANDOM_STATE
)
)

meta_results = []

for params in meta_candidates:

n_pos = meta_train["y"].sum()
n_neg = len(meta_train) - n_pos

pos_weight = (
n_neg / n_pos
if n_pos > 0
else 1.0
)

model = LGBMClassifier(
**params,
scale_pos_weight=pos_weight,
random_state=RANDOM_STATE,
verbosity=-1
)

model.fit(
meta_train[META_FEATURES],
meta_train["y"]
)

probs = model.predict_proba(
meta_valid[META_FEATURES]
)[:, 1]

ap = average_precision_score(
meta_valid["y"],
probs
)

meta_results.append({
	"params": params,
	"AP_2023": ap
})

meta_results = sorted(
meta_results,
key=lambda x: x["AP_2023"],
reverse=True
)

BEST_META_PARAMS = meta_results[0]["params"]

print("\nBest meta parameters:")
print(BEST_META_PARAMS)


# ============================================================
# 16. FIT DEVELOPMENT STACK AND VALIDATE ON 2024
# ============================================================

# First fit meta learner on all legitimate OOF data
n_pos_meta = oof_dev["y"].sum()
n_neg_meta = len(oof_dev) - n_pos_meta

meta_weight = (
n_neg_meta / n_pos_meta
if n_pos_meta > 0
else 1.0
)

meta_dev = LGBMClassifier(
**BEST_META_PARAMS,
scale_pos_weight=meta_weight,
random_state=RANDOM_STATE,
verbosity=-1
)

meta_dev.fit(
oof_dev[META_FEATURES],
oof_dev["y"]
)


# Fit each base learner on 2021-2023
development_models = {}

val_probabilities = {}

for model_name in BASE_NAMES:

prep, model = fit_model(
model_name,
BEST_PARAMS[model_name],
X_dev,
y_dev
)

development_models[model_name] = (
prep,
model
)

val_probabilities[
model_name
] = predict_probability(
prep,
model,
X_val
)


stack_val_X = pd.DataFrame({
	name: val_probabilities[name]
	for name in BASE_NAMES
})

val_probabilities["Stacked"] = (
meta_dev.predict_proba(
stack_val_X
)[:, 1]
)


# ============================================================
# 17. METRICS
# ============================================================

def threshold_free_metrics(
y_true,
y_prob
):

return {
	"AP": average_precision_score(
	y_true,
	y_prob
	),
	
	"ROC_AUC": roc_auc_score(
	y_true,
	y_prob
	),
	
	"Brier": brier_score_loss(
	y_true,
	y_prob
	),
	
	"LogLoss": log_loss(
	y_true,
	y_prob,
	labels=[0, 1]
	)
}


def optimal_f1_threshold(
y_true,
y_prob
):

precision, recall, thresholds = (
precision_recall_curve(
y_true,
y_prob
)
)

# Last precision/recall value has no matching threshold
precision = precision[:-1]
recall = recall[:-1]

denom = precision + recall

f1 = np.divide(
2 * precision * recall,
denom,
out=np.zeros_like(denom),
where=denom != 0
)

idx = np.argmax(f1)

return thresholds[idx]


def threshold_metrics(
y_true,
y_prob,
threshold
):

y_pred = (
np.asarray(y_prob) >= threshold
).astype(int)

return {
	"Threshold": threshold,
	
	"Precision": precision_score(
	y_true,
	y_pred,
	zero_division=0
	),
	
	"Recall": recall_score(
	y_true,
	y_pred,
	zero_division=0
	),
	
	"F1": f1_score(
	y_true,
	y_pred,
	zero_division=0
	)
}


# ============================================================
# 18. SELECT THRESHOLDS USING 2024 ONLY
# ============================================================

VALIDATION_THRESHOLDS = {}

validation_rows = []

for model_name, probs in val_probabilities.items():

threshold = optimal_f1_threshold(
y_val,
probs
)

VALIDATION_THRESHOLDS[
model_name
] = threshold

row = {
	"Model": model_name
}

row.update(
threshold_free_metrics(
y_val,
probs
)
)

row.update(
threshold_metrics(
y_val,
probs,
threshold
)
)

validation_rows.append(row)

validation_results = pd.DataFrame(
validation_rows
).set_index("Model")

print("\n2024 VALIDATION RESULTS")
print(validation_results)

print("\nThresholds fixed from 2024:")
print(VALIDATION_THRESHOLDS)


# ============================================================
# 19. FINAL TEMPORAL OOF USING DATA THROUGH 2024
# ============================================================

pre2025_df = df[
df[YEAR_COL] <= 2024
].reset_index(drop=True)

# This produces:
# 2021 -> 2022
# 2021-2022 -> 2023
# 2021-2023 -> 2024
final_oof = generate_temporal_oof(
pre2025_df,
BEST_PARAMS
)

print("\nFinal meta-training OOF:")
print(
final_oof.groupby("YEAR")["y"].agg(
["count", "mean"]
)
)


# ============================================================
# 20. FIT FINAL META-LEARNER
# ============================================================

n_pos_final_meta = final_oof["y"].sum()
n_neg_final_meta = (
len(final_oof) - n_pos_final_meta
)

final_meta_weight = (
n_neg_final_meta / n_pos_final_meta
if n_pos_final_meta > 0
else 1.0
)

final_meta = LGBMClassifier(
**BEST_META_PARAMS,
scale_pos_weight=final_meta_weight,
random_state=RANDOM_STATE,
verbosity=-1
)

final_meta.fit(
final_oof[META_FEATURES],
final_oof["y"]
)


# ============================================================
# 21. REFIT BASE MODELS ON ALL 2021-2024 DATA
# ============================================================

X_pre2025 = pre2025_df[
features
].copy()

y_pre2025 = pre2025_df[
TARGET
].copy()

final_models = {}
test_probabilities = {}

for model_name in BASE_NAMES:

prep, model = fit_model(
model_name,
BEST_PARAMS[model_name],
X_pre2025,
y_pre2025
)

final_models[
model_name
] = (prep, model)

test_probabilities[
model_name
] = predict_probability(
prep,
model,
X_test
)


stack_test_X = pd.DataFrame({
	name: test_probabilities[name]
	for name in BASE_NAMES
})

test_probabilities["Stacked"] = (
final_meta.predict_proba(
stack_test_X
)[:, 1]
)


# ============================================================
# 22. FINAL 2025 EVALUATION
# Thresholds come ONLY from 2024
# ============================================================

test_rows = []

for model_name, probs in test_probabilities.items():

row = {
	"Model": model_name
}

row.update(
threshold_free_metrics(
y_test,
probs
)
)

row.update(
threshold_metrics(
y_test,
probs,
VALIDATION_THRESHOLDS[model_name]
)
)

test_rows.append(row)


test_results = pd.DataFrame(
test_rows
).set_index("Model")

print("\nFINAL 2025 OUT-OF-TIME RESULTS")
print(test_results)