import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from xenonpy.datatools import preset
from xenonpy.descriptor import Compositions
from composition_parser import parse_composition
from mp_hydrogenation_energy import MPHydrogenationEnergy
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold,SelectFromModel,SequentialFeatureSelector
from sklearn.linear_model import LassoCV, MultiTaskLassoCV


def load_dataset(file_path, target=None):
    """
    Load hydrogenation data from a CSV file. Treat Composition_Formula as a feature and choose a target variable if specified.
    
    Parameters:
    file_path (str): Path to the CSV file.
    target (str): Name of the target variable column. If None, no target variable is set.
    
    Returns:
    pd.Series: Loaded compositions.
    pd.DataFrame: DataFrame of features derived from compositions.
    pd.Series or None: Target variable if specified, otherwise None.
    """
    df = pd.read_csv(file_path)
    if 'Composition_Formula' not in df.columns:
        raise ValueError("The dataset must contain a 'Composition_Formula' column.")
    compositions = df['Composition_Formula']
    return compositions, get_features_from_compositions(compositions), df[target] if target else None


def get_features_from_compositions(compositions):
    """
    Convert compositions to features using xenonpy.
    
    Parameters:
    compositions (pd.Series): Series of composition formulas.
    
    Returns:
    pd.DataFrame: DataFrame of features derived from compositions.
    """
    composition_data = [parse_composition(comp) for comp in compositions]
    calculator = Compositions()
    return calculator.transform(composition_data)


def split_and_scale(X, y, test_size=0.2, random_state=42):
    """
    Split the data into training and testing sets, and scale the features.
    
    Parameters:
    X (pd.DataFrame): Features.
    y (pd.Series): Target variable.
    test_size (float): Proportion of the dataset to include in the test split.
    random_state (int): The seed used by the random number generator.

    Returns:
    X_train, X_test, y_train, y_test: Split and scaled data.
    """
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Turn the scaled data back into DataFrames for easier handling
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns, index=y_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns, index=y_test.index)

    return X_train_scaled, X_test_scaled, y_train, y_test


def low_variance_feature_selection(X, threshold=0.0):
    """
    Remove features with variance below a specified threshold.
    
    Parameters:
    X (pd.DataFrame): DataFrame of features.
    threshold (float): Variance threshold below which features will be removed.
    
    Returns:
    pd.DataFrame: DataFrame of features with low variance features removed.
    """
    vt = VarianceThreshold(threshold=threshold)
    vt.fit(X)
    return X.iloc[:, vt.get_support()]


def hierarchical_clustering_feature_selection(X, y=None, threshold=1.0, selection_method='first'):
    """
    Perform hierarchical clustering on features and select representative features from each cluster.
    
    Parameters:
    X (pd.DataFrame): DataFrame of features.
    y (pd.Series): Target variable, only used for selection_method='target_correlation'.
    threshold (float): Distance threshold for clustering. Features within this distance will be clustered together.
    selection_method (str): Method for selecting representative features from each cluster ('first', 'last', 'target_correlation').
    Returns:
    pd.DataFrame: DataFrame of selected representative features from each cluster.
    """
    # Determine correlation matrix and convert it to a distance matrix
    correlation_matrix = X.corr(method='spearman')
    distance_matrix = 1 - correlation_matrix.abs()

    # Perform hierarchical clustering
    Z = linkage(squareform(distance_matrix), method='ward')

    # Form flat clusters based on the specified threshold
    clusters = fcluster(Z, t=threshold, criterion='distance')

    # Select one representative feature from each cluster
    selected_features = []
    for cluster_id in np.unique(clusters):
        cluster_features = X.columns[clusters == cluster_id]
        
        if selection_method == 'first':
            selected_features.append(cluster_features[0])
        elif selection_method == 'last':
            selected_features.append(cluster_features[-1])
        elif selection_method == 'target_correlation':
            if y is None:
                raise ValueError("y must be provided for selection_method='target_correlation'")

            # Turn y into a DataFrame if it's a Series for consistent handling
            if isinstance(y, pd.Series):
                y = y.to_frame()

            # Calculate the correlation of each feature in the cluster with the target variable(s)
            correlations = y.apply(X[cluster_features].corrwith, axis=0, method='spearman')

            # Select the feature with the highest meanabsolute correlation with the target variable(s)
            selected_features.append(correlations.abs().mean(axis=1).idxmax())
        else:
            raise ValueError(f"Unknown selection_method: {selection_method}")

    # Return the DataFrame containing only the selected features
    X_selected = X[selected_features]
    print(f"Selected {X_selected.shape[1]} features out of {X.shape[1]} total features.")
    return X_selected


def lasso_feature_selection(X, y, **kwargs):
    """
    Perform Lasso feature selection on the dataset.
    
    Parameters:
    X (pd.DataFrame): DataFrame of features.
    y (pd.Series): Target variable(s).
    
    Returns:
    pd.DataFrame: DataFrame of selected features.
    """
    # Set up Lasso for feature selection
    if y.ndim > 1 and y.shape[1] > 1:
        lasso = MultiTaskLassoCV(**kwargs)
    else:
        lasso = LassoCV(**kwargs)

    # Perform sequential feature selection with lasso as the estimator
    sfs = SequentialFeatureSelector(lasso, scoring='r2', tol=1e-2, cv=5, n_jobs=-1)
    sfs.fit(X, y)
    X_sfs = X.iloc[:, sfs.get_support()]

    # Lasso potentially discards features selected by SFS
    lasso.fit(X_sfs, y)
    model = SelectFromModel(lasso, prefit=True)

    # Print some information about the selected features
    X_selected = X_sfs.iloc[:, model.get_support()]
    print(f"Selected {X_selected.shape[1]} features out of {X.shape[1]} total features.")
    print(f"Best alpha: {lasso.alpha_}")

    return X_selected


if __name__ == "__main__":
    datafile = 'training_data/ML-HYDPARK_v0.0.5.csv'
    targets = ['Heat_of_Formation_kJperMolH2', 'LnEquilibrium_Pressure_25C']
    MP_API_KEY = None  # Replace with your Materials Project API key if needed
    random_seed = 42  # For reproducibility

    # Load dataset
    preset.sync('elements_completed')
    compositions, X_full, y = load_dataset(datafile, targets)

    # Load average hydrogenation energy (from materialsproject data)
    mp_data = MPHydrogenationEnergy(api_key=MP_API_KEY)
    mp_data.update_hydrogenation_data()
    mp_avg_hydrogenation = mp_data.get_average_hydrogenation_energy(compositions)
    mp_avg_hydrogenation = pd.Series(mp_avg_hydrogenation, name='average_hydrogenation_energy')

    # Apply splitting and scaling
    X, X_test, y, y_test = split_and_scale(X_full, y, test_size=0.2, random_state=random_seed)
    
    # Save full dataset before feature selection
    data_full = pd.concat([compositions.iloc[y.index], X, y], axis=1)
    data_full.to_excel(f'training_data/training_data_full.xlsx', index=False)
    data_test = pd.concat([compositions.iloc[y_test.index], X_test, y_test], axis=1)
    data_test.to_excel(f'training_data/testing_data_full.xlsx', index=False)
    print(f"Loaded {len(compositions)} compositions with {X.shape[1]} features.")

    # Remove features that are the same across the whole dataset (low variance features)
    print("\nRemoving features with zero variance...")
    X = low_variance_feature_selection(X, threshold=0.0)
    print(f"Features remaining: {X.shape[1]}")

    # Select features for each target separately
    X_common = X.copy()  # Keep copy for tracking common features across targets
    for target in targets:
        print(f"\nPerforming feature selection for target: {target}")
        y_target = y[target]
        X_selected = lasso_feature_selection(X, y_target, cv=5, alphas=100, eps=1e-3,
                                             max_iter=10000, selection='random', random_state=random_seed, n_jobs=-1)

        # Reduce common features across targets accordingly
        X_common = X_common[X_selected.columns.intersection(X_common.columns)]

        # Save reduced dataset
        data_reduced = pd.concat([compositions, X_selected, mp_avg_hydrogenation, y], axis=1)
        data_reduced.to_excel(f'training_data/training_data_{target}_reduced-features.xlsx', index=False)
        print("The selected features are:")
        for col in X_selected.columns:
            print(f"    {col}")

    # Save dataset with common features across all targets
    data_common = pd.concat([compositions, X_common, mp_avg_hydrogenation, y], axis=1)
    data_common.to_excel(f'training_data/training_data_all-targets_common-features.xlsx', index=False)
    print("\nThe common features across all targets are:")
    for col in X_common.columns:
        print(f"    {col}")

    # Select features for both targets together
    print("\nPerforming feature selection for all targets together.")
    X_selected = lasso_feature_selection(X, y, cv=5, alphas=100, eps=1e-3,
                                         max_iter=10000, selection='random', random_state=random_seed, n_jobs=-1)

    # Save reduced dataset
    data_reduced = pd.concat([compositions, X_selected, mp_avg_hydrogenation, y], axis=1)
    data_reduced.to_excel(f'training_data/training_data_all-targets_reduced-features.xlsx', index=False)
    print("The selected features are:")
    for col in X_selected.columns:
        print(f"    {col}")
