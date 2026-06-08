"""
Data Analytics II: Self Study Part 2

Assignment by: Livia Stumpp

"""

# Data Analytics II: Self Study Part 2

# import modules
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import my_functions as myf

# ensure that PATH coincides with your working directory.
PATH = Path.cwd()

# define the name for the output file
OUTPUT_NAME = 'selfstudy2_output'

# save the console output in parallel to a txt file
orig_stdout = sys.stdout
sys.stdout = myf.Output(path=str(PATH), name=OUTPUT_NAME)

# define data name
DATANAME = 'data_93_clean.csv'

# load in data using pandas
data = pd.read_csv(PATH / DATANAME)

# Keep only Region A
dfA = data[data['region'] == 'a'].copy()

# My solutions
# ----------------------------------------------------------------------------- #

#%% 6: Instrument Validation -------------------------------------------------- #

#a) Balance check with offer

# pre-treatment covariates 
COVS = (
    'age', 'gender', 'education', 'baseline_income',
    'unemp_duration', 'immigrant',
    'language_score', 'special_trainings', 'disability' , 'employment_gaps'
)

# Run balance check
balance_offer = myf.balance_check(
    data=dfA,
    treatment='offer',
    variables=COVS
)

#b) Estimate first stage relationship offer/takeup

Y_fs = dfA['takeup'].values             # endogenous variable D
Z = dfA['offer'].values.reshape(-1, 1)  # instrument
Xcov = dfA[list(COVS)].values          # controls

n = len(dfA)

X_fs = np.column_stack([np.ones(n), Z, Xcov])

beta_fs, D_hat = myf.ols_predict(Y_fs, X_fs)

coef_names_fs = ['intercept', 'offer'] + list(COVS)
print('-' * 70)
print('First stage: takeup on offer and covariates')
print('-' * 70)
for name, coef in zip(coef_names_fs, beta_fs):
    print(f'{name:20s}: {coef:8.4f}')

beta_offer = beta_fs[1]
print('\nCoefficient on offer (first stage):', round(beta_offer, 4))

#c) First stage F-statistic

res_fs = Y_fs - D_hat
RSS = res_fs @ res_fs
TSS = np.sum((Y_fs - Y_fs.mean())**2)
R2 = 1 - RSS / TSS

k = X_fs.shape[1]        # number of parameters (intercept + offer + covariates)
q = 1                    # number of instrument coefficients we care about (offer)
F = (R2 / q) / ((1 - R2) / (n - k))

print(f'First-stage R^2: {R2:.4f}')
print(f'First-stage F-statistic for offer: {F:.4f}')


#%% 8: IV Estimation ---------------------------------------------------------- #

#a) ITT

itt_table = myf.ate_md(outcome=dfA['outcome'], treatment=dfA['offer'])

itt_est = itt_table['ATE'].iloc[0]
itt_se  = itt_table['SE'].iloc[0]
itt_tval = itt_table['t-value'].iloc[0]
itt_pval = itt_table['p-value'].iloc[0]

print('-' * 70)
print('ITT: Effect of Being Offered Training (Reduced Form)')
print('-' * 70)
print(f'{"Estimand":<25s} {"Estimate":>10s} {"SE":>10s} {"t-value":>10s} {"p-value":>10s}')
print('-' * 70)
print(f'{"ITT (offer → outcome)":<25s} {itt_est:>10.4f} {itt_se:>10.4f} {itt_tval:>10.4f} {itt_pval:>10.4f}')
print('-' * 70)


#b) LATE using Wald estimator

Y = dfA['outcome'].values
D = dfA['takeup'].values
Z = dfA['offer'].values

late, rf, fs = myf.wald_late(Y, D, Z)

# bootstrap se for LATE

late_se = myf.wald_late_bootstrap(Y, D, Z, B=500)
late_tval = late / late_se

print('-' * 70)
print('LATE: Wald Estimator (no covariates)')
print('-' * 70)
print(f'{"Estimand":<25s} {"Estimate":>10s} {"SE":>10s} {"t-value":>10s}')
print('-' * 70)
print(f'{"Reduced form (ITT)":<25s} {rf:>10.4f}')
print(f'{"First stage (Δ takeup)":<25s} {fs:>10.4f}')
print(f'{"LATE (Wald)":<25s} {late:>10.4f} {late_se:>10.4f} {late_tval:>10.4f}')
print('-' * 70)


#c) 2SLS

Xcov = dfA[list(COVS)].values
Y = dfA['outcome'].values
D = dfA['takeup'].values
Z = dfA['offer'].values.reshape(-1, 1)
n = len(dfA)

beta_fs, beta_ss, D_hat = myf.twosls(Y, D, Z, Xcov)

# Print key coefficients
coef_names_fs = ['intercept', 'offer'] + list(COVS)
print('-' * 70)
print('First stage (takeup ~ offer + X)')
print('-' * 70)
for name, coef in zip(coef_names_fs, beta_fs):
    print(f'{name:20s}: {coef:8.4f}')

coef_names_ss = ['intercept', 'takeup_IV'] + list(COVS)
print('\n' + '-' * 70)
print('Second stage (2SLS: outcome ~ takeup_hat + X)')
print('-' * 70)
for name, coef in zip(coef_names_ss, beta_ss):
    print(f'{name:20s}: {coef:8.4f}')

beta_2sls = beta_ss[1]
print('\n2SLS LATE estimate (with covariates):', round(beta_2sls, 3))

# bootstrap se for 2SLS

se_2sls = myf.twosls_bootstrap(Y, D, Z, Xcov, B=500)
print(f'2SLS SE (bootstrap): {se_2sls:.4f}')


# ----------------------------------------------------------------------------- #
# close output file and restore stdout
sys.stdout.output.close()
sys.stdout = orig_stdout











