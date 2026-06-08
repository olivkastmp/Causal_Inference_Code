"""
Data Analytics II: PC1 Functions.

University of St. Gallen.
"""

# import modules here
import sys
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import os


# set pandas printing option to see all columns of the data
pd.set_option('display.max_columns', 100)
# and without breaking the dataframe into several lines
pd.set_option('expand_frame_repr', False)
# justify the headers for pandas dataframes
pd.set_option('display.colheader_justify', 'right')


# define an Output class for simultaneous console - file output
class Output():
    """Output class for simultaneous console/file output."""

    def __init__(self, path, name):

        self.terminal = sys.stdout
        self.output = open(path + '/' + name + ".txt", "w")

    def write(self, message):
        """Write both into terminal and file."""
        self.terminal.write(message)
        self.output.write(message)

    def flush(self):
        """Python 3 compatibility."""


# own procedure for a balance check
def balance_check(data, treatment, variables):
    """
    Check covariate balance.

    Parameters
    ----------
    data : TYPE: pd.DataFrame
        DESCRIPTION: data on which balancing checks should be conducted
    treatment : TYPE: string
        DESCRIPTION: name of the binary treatment variable
    variables : TYPE: tuple
        DESCRIPTION: names of the variables for balancing checks

    Returns
    -------
    Returns and Prints the Table of Descriptive Balancing Checks
    """
    # create storage for output as an empty dictionary for easy value fill
    balance = {}
    # loop over variables
    for varname in variables:
        # define according to treatment status by logical vector of True/False
        # set treated and control apart using the location for subsetting
        # using the .loc both labels as well as booleans are allowed
        treated = data.loc[data[treatment] == 1, varname]
        control = data.loc[data[treatment] == 0, varname]
        # compute difference in means between treated and control
        mdiff = treated.mean() - control.mean()
        # compute the corresponding standard deviation of the difference
        # squared root of sum of variance of treated scaled by the number of
        # treated + variance of control scaled by the number of controls
        mdiff_std = (np.sqrt(treated.var() / len(treated)
                     + control.var() / len(control)))
        # compute the t-value for the difference
        mdiff_tval = mdiff / mdiff_std
        # compute pvalues based on the normal distribution (requires scipy)
        # sf stands for the survival function (also defined as 1 - cdf)
        mdiff_pval = stats.norm.sf(abs(mdiff_tval)) * 2  # twosided
        # compute the standardized difference
        sdiff = abs(mdiff / np.sqrt((treated.var() + control.var()) / 2)) * 100
        # combine values
        balance[varname] = [treated.mean(), control.mean(),
                            mdiff, mdiff_std, mdiff_tval, mdiff_pval, sdiff]
    # convert the dictionary to dataframe for a nicer output and name rows
    # pandas dataframe will automatically take the keys as columns if the
    # data input is a dictionary. Transpose for having the stats as columns
    balance = pd.DataFrame(balance,
                           index=["Treated", "Control", "MeanDiff", "Std",
                                  "tVal", "pVal", "StdDiff"]).transpose()
    # print the descriptives (\n inserts a line break)
    print('Balancing Checks:', '-' * 80,
          round(balance, 2), '-' * 80, '\n\n', sep='\n')
    # return results
    return balance


# ATE estimation by mean differences
def ate_md(outcome, treatment):
    """
    Estimate ATE by differences in means.

    Parameters
    ----------
    outcome : TYPE: pd.Series
        DESCRIPTION: vector of outcomes
    treatment : TYPE: pd.Series
        DESCRIPTION: vector of treatments

    Returns
    -------
    results : ATE with Standard Error
    """
    # outcomes y according to treatment status by logical vector of True/False
    # set treated and control apart using the location for subsetting
    # using the .loc both labels as well as booleans are allowed
    y_1 = outcome.loc[treatment == 1]
    y_0 = outcome.loc[treatment == 0]
    # compute ATE and its standard error and t-value
    ate = y_1.mean() - y_0.mean()
    ate_se = np.sqrt(y_1.var() / len(y_1) + y_0.var() / len(y_0))
    ate_tval = ate / ate_se
    # compute pvalues based on the normal distribution (requires scipy)
    # sf stands for the survival function (also defined as 1 - cdf)
    ate_pval = stats.norm.sf(abs(ate_tval)) * 2  # twosided
    # alternatively ttest_ind() could be used directly
    # stats.ttest_ind(a=y_1, b=y_0, equal_var=False)
    # convert the dictionary to dataframe for a nicer output and name rows
    # pandas dataframe will automatically take the keys as columns if the
    # data input is a dictionary. Transpose for having the stats as columns
    result = pd.DataFrame([ate, ate_se, ate_tval, ate_pval],
                          index=['ATE', 'SE', 't-value', 'p-value'],
                          columns=['MeanDiff']).transpose()
    # return and print result (\n inserts a line break)
    print('ATE Estimate by Difference in Means:', '-' * 80,
          'Dependent Variable: ' + outcome.name, '-' * 80,
          round(result, 2), '-' * 80, '\n\n', sep='\n')
    # return the resulting dataframe too
    return result


# own procedure for testing the differences
def test_diff(means, serrors):
    """
    Test for differences in means.

    Parameters
    ----------
    means : TYPE: tuple
        DESCRIPTION: means of sample 1 and sample 2
    serrors : TYPE: tuple
        DESCRIPTION: standard errors of sample 1 and sample 2

    Returns
    -------
    result: mean, se, t-value and p-value for test if difference is zero.
    """
    # get the difference of the means
    mean_diff = means[0] - means[1]
    # get standard error for the difference
    se_diff = np.sqrt(serrors[0] ** 2 + serrors[1] ** 2)
    # get t-value
    t_val = mean_diff / se_diff
    # compute pvalues based on the normal distribution (requires scipy)
    p_val = stats.norm.sf(abs(t_val)) * 2  # twosided
    # bind result into dataframe
    result = pd.DataFrame([mean_diff, se_diff, t_val, p_val],
                          index=['coef', 'se', "t-value", "p-value"],
                          columns=['Diff in Means']).transpose()
    # print the result (\n inserts a line break)
    print('Results for Test if Difference in Means is Zero:', '-' * 80,
          round(result, 2), '-' * 80, '\n\n', sep='\n')
    # return the result
    return result

# own adjusted summary statistics

def my_summary_stats(df):
    """
    Compute adjusted summary statistics for all columns in a DataFrame.

    Returns a dataframr with mean, var, std, min, max, n_missing, n_unique, n_obs
    """
    rows = []

    for col in df.columns:
        series = df[col]

        # Only use non-missing values for mean/var/std/min/max
        non_missing = series.dropna()

        row = {
            'varname': col,
            'mean': non_missing.mean(),
            'var': non_missing.var(),
            'std': non_missing.std(),
            'min': non_missing.min(),
            'max': non_missing.max(),
            'n_missing': series.isna().sum(),
            'n_unique': series.nunique(dropna=True),
            'n_obs': len(series)
        }
        rows.append(row)

    result = pd.DataFrame(rows)
    print('-' * 70)
    print('My summary statistics')
    print('-' * 80)
    print(result.round(3))
    print('-' * 70)

    return result

# function for histograms

def plot_histograms(df, varnames, save_dir=None, bins=30):
    
    """
    Plot histograms for specified variables.

    Parameters: df, varnames, save_dir, bins
  
    """
    # If a directory is given, create it if it does not exist
    if save_dir is not None:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

    for v in varnames:
        if v not in df.columns:
            print(f'Variable {v} not found in DataFrame, skipping.')
            continue

        # Create a new figure for each variable
        plt.figure()
        df[v].dropna().hist(bins=bins)    # drop missing values
        plt.title(v)
        plt.xlabel(v)
        plt.ylabel('Frequency')

        if save_dir is not None:
            filename = os.path.join(save_dir, f'hist_{v}.png')
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            print(f'Saved histogram for {v} to {filename}')

        # Show the plot when running interactively
        plt.show()
        plt.close()
