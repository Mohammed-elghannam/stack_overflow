# utils.py

# ==========================================
# 1. Imports
# ==========================================
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MultiLabelBinarizer

# ==========================================
# 3. Helper Functions
# ==========================================

def one_hot_encoding(raw_df, ROLE_COLS, TECH_COLS) -> dict:
    """
    
        Performs Multi-Label One-Hot Encoding on specified columns containing lists of values.

        This function iterates through the provided role and tech columns, applying 
        Scikit-Learn's MultiLabelBinarizer to convert list-like cells (e.g., ['Python', 'SQL']) 
        into separate binary columns (0s and 1s) for each unique item.

        Args:
            raw_df (pd.DataFrame): The input DataFrame containing the raw data.
            ROLE_COLS (list): A list of column names representing job roles to be encoded.
            TECH_COLS (list): A list of column names representing technical skills to be encoded.

        Returns:
            dict: A dictionary where keys are the original column names and values are 
                the corresponding one-hot encoded DataFrames.
        
        Example:
            >>> encoded_data = one_hot_encoding(df, ['DevType'], ['LanguageWorkedWith'])
            >>> print(encoded_data['DevType'].head())
    
    """
    
    df = raw_df.copy()
    encoded_dfs = {}
    for col in ROLE_COLS + TECH_COLS:
        binarizer = MultiLabelBinarizer()
        data_0_1 = binarizer.fit_transform(df[col])
        encoded_df = pd.DataFrame(data_0_1,
                                columns=binarizer.classes_,
                                index=df[col].index)
        encoded_dfs[col] = encoded_df
    
    return encoded_dfs


def calculate_quality(ground_truth, predictions, metric_function, sort_values=False):
    """

    Calculates a specific evaluation metric for each class (column) in a multi-label classification task.

    This function iterates through every column (job role) in the predictions and ground truth,
    applies the provided metric function (e.g., accuracy, f1_score), and returns the results
    as a pandas Series. The scores are multiplied by 100 and rounded to 2 decimal places for readability.

    Args:
        ground_truth (pd.DataFrame): The actual target values. Columns represent classes (roles).
        predictions (pd.DataFrame): The predicted values from the model. Must have the same columns as ground_truth.
        metric_function (callable): A function that accepts (y_true, y_pred) and returns a float score. 
                                    Examples: sklearn.metrics.accuracy_score, sklearn.metrics.f1_score.
        sort_values (bool, optional): If True, sorts the resulting Series by score in ascending order. 
                                      Defaults to False.

    Returns:
        pd.Series: A Series where the index corresponds to class names (columns) and values are the 
                   calculated scores (percentage, 0-100).

    Example:
        >>> from sklearn.metrics import accuracy_score
        >>> accuracy_per_role = calculate_quality(y_test, y_pred_df, accuracy_score, sort_values=True)
        >>> print(accuracy_per_role)
        Designer          85.50
        Data Scientist    92.10
        dtype: float64
    
    """
    quality_scores = {}
    for col in predictions.columns:
        role_pred  = predictions[col].copy()
        role_truth = ground_truth[col].copy()
        quality_scores[col] = round(metric_function(role_truth, role_pred) * 100, 2)
        
    quality_scores = pd.Series(quality_scores.values(), index=quality_scores.keys())
    if sort_values:
        quality_scores = quality_scores.sort_values()
    
    return quality_scores




def balance_binary_classes(df: pd.DataFrame, samples_per_class: int = 1200, random_state: int = 0) -> pd.DataFrame:
    """
    Resamples (upsamples or downsamples) a DataFrame based on binary class columns 
    to ensure every class has a specific number of samples.

    This function iterates through every column in the provided DataFrame. It assumes 
    each column represents a binary class (0 or 1). It filters for rows where the 
    class is 1, then samples to match 'samples_per_class'.

    Args:
        df (pd.DataFrame): The input DataFrame containing only the binary class 
            columns (one-hot encoded).
        samples_per_class (int, optional): The target number of samples for each 
            class. Defaults to 1200.
        random_state (int, optional): Seed for the random number generator to 
            ensure reproducibility. Defaults to 0.

    Returns:
        pd.DataFrame: A new DataFrame containing the concatenated resampled data.
    """
    resampled_roles = []

    for role_col in df.columns:
        # Filter for rows where the current role is active (1)
        sub_df = df.loc[df[role_col] == 1].copy()
        
        # Handle empty classes to avoid errors
        if sub_df.empty:
            continue

        if len(sub_df) < samples_per_class:
            # Upsample: sample with replacement
            sub_df = sub_df.sample(samples_per_class, replace=True, random_state=random_state)
        else:
            # Downsample: sample without replacement
            sub_df = sub_df.sample(samples_per_class, replace=False, random_state=random_state)

        resampled_roles.append(sub_df)

    # Combine all resampled subsets into one DataFrame
    return pd.concat(resampled_roles)