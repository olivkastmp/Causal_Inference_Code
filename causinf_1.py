"""
Data Analytics II: Self Study Part 1

Assignment by: Livia Stumpp

"""

# Data Analytics II: Self Study Part 1

# import modules
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats
from sklearn.linear_model import LogisticRegression
import my_functions as myf

# ensure that PATH coincides with your working directory.
PATH = Path.cwd()

# define the name for the output file
OUTPUT_NAME = 'selfstudy1_output'

# save the console output in parallel to a txt file
orig_stdout = sys.stdout
sys.stdout = myf.Output(path=str(PATH), name=OUTPUT_NAME)

# define data name
DATANAME = 'data_93.csv'

# load in data using pandas
data = pd.read_csv(PATH / DATANAME)

# My solutions
# ----------------------------------------------------------------------------- #

#%% 1: Data preparation ------------------------------------------------------- #

# ---- Step 1: Drop post-treatment ------------------------ #
post_treatment_vars = ['active_participation', 'course_hours_completed', 'diploma_awarded']
data = data.drop(columns=post_treatment_vars)
print(f"\n[POST-TREATMENT] Dropped: {post_treatment_vars}")

# ---- Step 2: Initial overview  -------------------------- #
print("\n--- Raw Data Overview ---")
print(data.dtypes)
print(f"\nMissing values per column:\n{data.isnull().sum()}")

# ---- Step 3: Remap region & education  ------------------ #

data['region'] = data['region'].apply(myf.standardize_region)

print(f"\n[EDUCATION] Unique values: {sorted(data['education'].unique())}")

edu_map = {
    'low': 0, 'Low': 0, 'LOW': 0,'0': 0,
    'med': 1, 'Med': 1, 'MED': 1, 'medium': 1, 'Medium': 1,'1': 1,
    'high': 2, 'High': 2, 'HIGH': 2,'2': 2, '3': 2,
    0: np.nan
}
data['education'] = data['education'].map(edu_map)
print(f"[EDUCATION] Mapped to numeric (0=low, 1=med, 2=high). "
      f"Unmapped → NaN: {data['education'].isnull().sum()}")

# ---- Step 4: Fix type of age ----------------------------- #
data['age'] = pd.to_numeric(data['age'], errors='coerce')
print(f"\n[AGE] Coerced to numeric. New NaN count: {data['age'].isnull().sum()}")

# ---- Step 4: Summary stats ------------------------------- #
myf.my_summary_stats(data.drop(columns=['region']))

# ---- Step 5: Drop miscoded observations and NAs ---------- #
miscoded_takeup = (data['takeup'] > 1)
data.loc[miscoded_takeup, 'takeup'] = np.nan

miscoded_unemp = (data['unemp_duration'] >= 999)
data.loc[miscoded_unemp, 'unemp_duration'] = np.nan

miscoded_age = (data['age'] >= 999)
data.loc[miscoded_age, 'age'] = np.nan

neg_income = (data['baseline_income'] < 0)
data.loc[neg_income, 'baseline_income'] = np.nan

neg_age= (data['age'] < 0)
data.loc[neg_age, 'age'] = np.nan

data = data.dropna()

# ---- Step 9: Summary stats on clean data ----------------- #
myf.my_summary_stats(data.drop(columns=['region']))
print(f"\n[REGION] Unique values: {sorted(data['region'].unique())}")


# ---- Step 10: Save clean date ---------------------------- #
clean_name = 'data_93_clean.csv'
data.to_csv(PATH / clean_name, index=False)
print(f"\n[SAVED] Clean data saved to: {clean_name}")
print(f"Final dataset: {data.shape[0]} rows × {data.shape[1]} columns")



#%% 2: Exploratory data analysis ---------------------------------------------- #
data = pd.read_csv(PATH / 'data_93_clean.csv')
covariates = [
    'age', 'gender', 'education', 'baseline_income',
    'unemp_duration', 'language_score', 'immigrant',
    'disability', 'employment_gaps', 'special_trainings'
]

# ---- Step 1: Summary stats by region -------------------- #
for region in ['a', 'b', 'c']:
    df_r = data[data['region'] == region]
    print(f"\n{'='*70}")
    print(f"Region {region} (n={len(df_r)})")
    print(f"{'='*70}")
    myf.my_short_stats(df_r.drop(columns=['region', 'id']))
    
print("\n Treatment rate by region")
takeup_rate = data.groupby('region')['takeup'].mean()
print(takeup_rate.round(3))

# ---- Step 2: Histograms by region ---------------------- #

myf.plot_hist_region(
    data,
    varnames=covariates + ['outcome'],
    regions=['a', 'b', 'c'],
    save_dir=str(PATH / 'histograms_by_region')
)

# ---- Step 3: Balance checks within each region --------- #

print("Balance Checks by Region ")
for region in ['a', 'b', 'c']:
    df_r = data[data['region'] == region].copy()
    print(f"\n{'='*70}")
    print(f"Region {region} (n={len(df_r)}, "
          f"treated={df_r['takeup'].sum():.0f}, "
          f"control={(1-df_r['takeup']).sum():.0f})")
    print(f"{'='*70}")
    # Only run balance if both treated and controls exist
    if df_r['takeup'].nunique() == 2:
        myf.balance_check(df_r, treatment='takeup', variables=covariates)
    else:
        print("Cannot compute balance: only one treatment status present.")

# ---- Step 4: Propensity score overlap ----------------- #

plots_dir = PATH / 'overlap_plots'
os.makedirs(plots_dir, exist_ok=True)

overlap_stats = {}

for region in ['a', 'b', 'c']:
    df_r = data[data['region'] == region].copy()
    X_r = df_r[covariates].values
    D_r = df_r['takeup'].values

    if df_r['takeup'].nunique() < 2:
        print(f"Region {region}: Only one treatment value — skipping.")
        continue

    # Fit propensity score
    p_hat = LogisticRegression(max_iter=1000).fit(X_r, D_r).predict_proba(X_r)[:, 1]
    p1, p0 = p_hat[D_r == 1], p_hat[D_r == 0]

    # Store and print overlap stats
    overlap_stats[region] = {
        'mean_p_treated': p1.mean(), 'mean_p_control': p0.mean(),
        'min_p_treated':  p1.min(),  'min_p_control':  p0.min(),
        'max_p_treated':  p1.max(),  'max_p_control':  p0.max(),
    }
    print(f"\nRegion {region} — Treated: [{p1.min():.3f}, {p1.max():.3f}]  "
          f"Control: [{p0.min():.3f}, {p0.max():.3f}]")

    # Plot and save overlap histogram
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(p0, bins=40, alpha=0.6, density=True, color='steelblue', label='Control')
    ax.hist(p1, bins=40, alpha=0.6, density=True, color='tomato',    label='Treated')
    ax.set(title=f'Region {region}: Propensity Score Overlap',
           xlabel='Propensity Score', ylabel='Density')
    ax.legend()
    plt.tight_layout()
    fig.savefig(plots_dir / f'overlap_region_{region}.png', dpi=150)
    plt.close()

print('-' * 70)
print("Overlap Summary")
print('-' * 70)
print(pd.DataFrame(overlap_stats).T.round(3))


# ---- Step 5: Distribution of covariates by treatment status ---- #

for var in covariates:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=False)
    for i, region in enumerate(['a', 'b', 'c']):
        df_r = data[data['region'] == region]
        treated = df_r.loc[df_r['takeup'] == 1, var].dropna()
        control = df_r.loc[df_r['takeup'] == 0, var].dropna()
        axes[i].hist(control, bins=25, alpha=0.6, label='Control',
                     color='steelblue', density=True)
        axes[i].hist(treated, bins=25, alpha=0.6, label='Treated',
                     color='tomato', density=True)
        axes[i].set_title(f'Region {region}')
        axes[i].set_xlabel(var)
        if i == 0:
            axes[i].set_ylabel('Density')
        axes[i].legend(fontsize=8)
    fig.suptitle(f'Distribution of {var} by Region and Treatment Status', y=1.01)
    plt.tight_layout()
    fig.savefig(plots_dir / f'covariate_{var}.png', dpi=150)
    plt.close()

print(f"Saved covariate distribution plots to: {plots_dir}")



#%% 3: Estimation under Selection on Observables ------------------------------ #

regions = ['a', 'c']
n_bootstrap = 500

# Create dataframe for a and c
df_A = data[data['region'] == 'a'].copy()
Y_A = df_A['outcome'].values
D_A = df_A['takeup'].values
X_A = df_A[covariates].values

df_C = data[data['region'] == 'c'].copy()
Y_C = df_C['outcome'].values
D_C = df_C['takeup'].values
X_C = df_C[covariates].values

# Propensity scores for a and c
p_A = LogisticRegression(max_iter=1000).fit(X_A, D_A).predict_proba(X_A)[:, 1]
p_C = LogisticRegression(max_iter=1000).fit(X_C, D_C).predict_proba(X_C)[:, 1]

# ---- Step 1: Raw mean differences -------------------- #


print("\n[1] Raw Mean Difference — Region A")
md_A = myf.ate_md(outcome=df_A['outcome'], treatment=df_A['takeup'])
ate_md_A  = md_A.loc['MeanDiff', 'ATE'].item()
se_md_A   = md_A.loc['MeanDiff', 'SE'].item()
tval_md_A = md_A.loc['MeanDiff', 't-value'].item()
pval_md_A = md_A.loc['MeanDiff', 'p-value'].item()

print("\n[1] Raw Mean Difference — Region C")
md_C = myf.ate_md(outcome=df_C['outcome'], treatment=df_C['takeup'])
ate_md_C  = md_C.loc['MeanDiff', 'ATE'].item()
se_md_C   = md_C.loc['MeanDiff', 'SE'].item()
tval_md_C = md_C.loc['MeanDiff', 't-value'].item()
pval_md_C = md_C.loc['MeanDiff', 'p-value'].item()


# ---- Step 2: Regression adjustment  ------------------ #

ate_reg_adj_A = myf.ate_reg_adj(Y_A, D_A, X_A)
se_reg_adj_A  = myf.bootstrap_se(Y_A, D_A, X_A, p_A, lambda y,d,x,p: myf.ate_reg_adj(y,d,x))
tval_reg_adj_A = ate_reg_adj_A / se_reg_adj_A
pval_reg_adj_A = stats.norm.sf(abs(tval_reg_adj_A)) * 2
print("\n[2] ATE Regression Adjustment — Region A")
print(f"  ATE={ate_reg_adj_A:.2f}  SE={se_reg_adj_A:.2f}  t={tval_reg_adj_A:.2f}  p={pval_reg_adj_A:.3f}")


ate_reg_adj_C = myf.ate_reg_adj(Y_C, D_C, X_C)
se_reg_adj_C  = myf.bootstrap_se(Y_C, D_C, X_C, p_C, lambda y,d,x,p: myf.ate_reg_adj(y,d,x))
tval_reg_adj_C = ate_reg_adj_C / se_reg_adj_C
pval_reg_adj_C = stats.norm.sf(abs(tval_reg_adj_C)) * 2
print("\n[2] ATE Regression Adjustment — Region C")
print(f"  ATE={ate_reg_adj_C:.2f}  SE={se_reg_adj_C:.2f}  t={tval_reg_adj_C:.2f}  p={pval_reg_adj_C:.3f}")


# ---- Step 3: Inverse probability weighting ----------- #

ate_ipw_A = myf.ate_ipw(Y_A, D_A, p_A)
se_ipw_A  = myf.bootstrap_se(Y_A, D_A, X_A, p_A, lambda y,d,x,p: myf.ate_ipw(y,d,p))
tval_ipw_A = ate_ipw_A / se_ipw_A
pval_ipw_A = stats.norm.sf(abs(tval_ipw_A)) * 2
print("\n[3] ATE IPW — Region A")
print(f"  ATE={ate_ipw_A:.2f}  SE={se_ipw_A:.2f}  t={tval_ipw_A:.2f}  p={pval_ipw_A:.3f}")

ate_ipw_C = myf.ate_ipw(Y_C, D_C, p_C)
se_ipw_C  = myf.bootstrap_se(Y_C, D_C, X_C, p_C, lambda y,d,x,p: myf.ate_ipw(y,d,p))
tval_ipw_C = ate_ipw_C / se_ipw_C
pval_ipw_C = stats.norm.sf(abs(tval_ipw_C)) * 2
print("\n[3] IPW — Region C")
print(f"  ATE={ate_ipw_C:.2f}  SE={se_ipw_C:.2f}  t={tval_ipw_C:.2f}  p={pval_ipw_C:.3f}")

# ---- Step 4: Doubly robust estimation ---------------- #

ate_dr_A = myf.ate_dr(Y_A, D_A, X_A, p_A)
se_dr_A  = myf.bootstrap_se(Y_A, D_A, X_A, p_A, myf.ate_dr)
tval_dr_A = ate_dr_A / se_dr_A
pval_dr_A = stats.norm.sf(abs(tval_dr_A)) * 2
print("\n[4] Doubly Robust — Region A")
print(f"  ATE={ate_dr_A:.2f}  SE={se_dr_A:.2f}  t={tval_dr_A:.2f}  p={pval_dr_A:.3f}")

ate_dr_C = myf.ate_dr(Y_C, D_C, X_C, p_C)
se_dr_C  = myf.bootstrap_se(Y_C, D_C, X_C, p_C, myf.ate_dr)
tval_dr_C = ate_dr_C / se_dr_C
pval_dr_C = stats.norm.sf(abs(tval_dr_C)) * 2
print("\n[4] Doubly Robust — Region C")
print(f"  ATE={ate_dr_C:.2f}  SE={se_dr_C:.2f}  t={tval_dr_C:.2f}  p={pval_dr_C:.3f}")

# ---- Step 5: Results summary for region a and b ------ #

results_A = pd.DataFrame({
    'ATE':   [ate_md_A,  ate_reg_adj_A, ate_ipw_A, ate_dr_A],
    'SE':    [se_md_A,   se_reg_adj_A,  se_ipw_A,  se_dr_A],
    't-val': [tval_md_A, tval_reg_adj_A, tval_ipw_A, tval_dr_A],
    'p-val': [pval_md_A, pval_reg_adj_A, pval_ipw_A, pval_dr_A],
}, index=['Mean Diff', 'Reg Adj', 'IPW', 'DR'])


results_C = pd.DataFrame({
    'ATE':   [ate_md_C,  ate_reg_adj_C, ate_ipw_C, ate_dr_C],
    'SE':    [se_md_C,   se_reg_adj_C,  se_ipw_C,  se_dr_C],
    't-val': [tval_md_C, tval_reg_adj_C, tval_ipw_C, tval_dr_C],
    'p-val': [pval_md_C, pval_reg_adj_C, pval_ipw_C, pval_dr_C],
}, index=['Mean Diff', 'Reg Adj', 'IPW', 'DR'])

print('-' * 70)
print('Treatment Effect Estimates for Region A')
print('-' * 70)
print(results_A)
print('-' * 70)

print('-' * 70)
print('Treatment Effect Estimates for Region C')
print('-' * 70)
print(results_C)
print('-' * 70)

# ----------------------------------------------------------------------------- #


