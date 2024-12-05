import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
from sklearn import mixture
import itertools
from scipy import linalg
import matplotlib as mpl
from itertools import combinations
from sklearn.datasets import make_classification
from itertools import permutations
from sklearn.metrics import accuracy_score
from sklearn.inspection import permutation_importance
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.patches as patches
# from matplotlib.lines import Line2D
# from functions import *
from ucimlrepo import fetch_ucirepo
import rpy2.robjects as robjects
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)



def find_best_mapping(labels1, labels2):
    unique_labels1 = list(set(labels1))
    unique_labels2 = list(set(labels2))

    best_match = 0
    best_mapping = None

    # Check if the number of unique labels in both sets are equal
    if len(unique_labels1) != len(unique_labels2):
        return None

    # Generate all possible mappings
    for perm in permutations(unique_labels2):
        mapping = {label1: label2 for label1,
                   label2 in zip(unique_labels1, perm)}
        mapped_labels1 = [mapping[label] for label in labels1]

        # Calculate match percentage

        match = accuracy_score(mapped_labels1, labels2)

        if match > best_match:
            best_match = match
            best_mapping = mapping

    return best_match, best_mapping


def plot(title, show=False):
    '''
    Draw the data points and the fitted mixture model.
    input:
        - title: title of plot and name with which it will be saved.
    '''
    fig = plt.figure(figsize=(8, 8))
    ax = fig.gca()
    ax.scatter(X[:, 0], X[:, 1], s=3, alpha=0.4)
    ax.scatter(gmm.mu[:, 0], gmm.mu[:, 1], c=gmm.colors)
    gmm.draw(ax, lw=3)
    ax.set_xlim((-12, 12))
    ax.set_ylim((-12, 12))

    plt.title(title)
    plt.savefig(f"./plots/{title.replace(':', '_')}")
    if show:
        plt.show()
    plt.clf()


def gen_data_make_classification(k=3,
                                 dim=5,
                                 points_per_cluster=1000,
                                 n_classes=4,
                                 n_clusters_per_class=1,
                                 random_state=42):
    '''
    Generates a random n-class classification problem.
    input:
        - k: Total number of clusters (irrespective of class)
        - dim: Number of features (Dimension of generated points)
        - points_per_cluster: Number of points to be generated for each cluster
        - n_classes: Number of classes (labels)
        - n_clusters_per_class: Number of clusters per class
    output:
        - X: Generated points
        - y: Class labels
    '''
    n_samples = k * points_per_cluster
    X, y = make_classification(n_samples=n_samples,
                               n_features=dim,
                               n_informative=dim,
                               n_redundant=0,
                               n_clusters_per_class=n_clusters_per_class,
                               n_classes=n_classes,
                               shuffle=True,
                               random_state=random_state)

    if dim == 2:
        plt.scatter(X[:, 0], X[:, 1], c=y, s=3, alpha=0.4)
        plt.show()

    return X, y


def plot_results(X, Y_, means, covariances, index, title):
    splot = plt.subplot(2, 1, 1 + index)
    for i, (mean, covar, color) in enumerate(zip(means, covariances, color_iter)):
        v, w = linalg.eigh(covar)
        v = 2.0 * np.sqrt(2.0) * np.sqrt(v)
        u = w[0] / linalg.norm(w[0])
        # as the DP will not use every component it has access to
        # unless it needs it, we shouldn't plot the redundant
        # components.
        if not np.any(Y_ == i):
            continue
        plt.scatter(X[Y_ == i, 0], X[Y_ == i, 1], 0.8, color=color)

        # Plot an ellipse to show the Gaussian component
        angle = np.arctan(u[1] / u[0])
        angle = 180.0 * angle / np.pi  # convert to degrees
        ell = mpl.patches.Ellipse(
            mean, v[0], v[1], angle=180.0 + angle, color=color)
        ell.set_clip_box(splot.bbox)
        ell.set_alpha(0.5)
        splot.add_artist(ell)

    # plt.xlim(-9.0, 5.0)
    # plt.ylim(-3.0, 6.0)
    plt.xticks(())
    plt.yticks(())
    plt.title(title)


def all_subsets(lst):
    subsets = []
    for i in range(len(lst) + 1):
        for combo in combinations(lst, i):
            if len(combo) >= 2:
                subsets.append(list(combo))
    return subsets


def get_limits(u, sd, num_sd=3):
    lower = u - (num_sd * sd)
    upper = u + (num_sd * sd)
    return lower, upper


def standard_gmm(X, n_components, plot=False, random_state=42):

    color_iter = itertools.cycle(
        ["navy", "c", "cornflowerblue", "gold", "darkorange"])

    # Fit a Gaussian mixture with EM
    gmm = mixture.GaussianMixture(n_components=n_components,
                                  covariance_type="full",
                                  init_params='k-means++',
                                  random_state=random_state).fit(X)
    if plot:
        plot_results(X, gmm.predict(X), gmm.means_, gmm.covariances_, 0,
                     "Gaussian Mixture")

        plt.show()
    return gmm


def dirichlet_gmm(X, n_components, plot=False):
    color_iter = itertools.cycle(
        ["navy", "c", "cornflowerblue", "gold", "darkorange"])

    # Fit a Dirichlet process Gaussian mixture
    dpgmm = mixture.BayesianGaussianMixture(n_components=n_components,
                                            covariance_type="full").fit(X)
    if plot:
        plot_results(
            X,
            dpgmm.predict(X),
            dpgmm.means_,
            dpgmm.covariances_,
            1,
            "Bayesian Gaussian Mixture with a Dirichlet process prior",
        )

        plt.show()
    return dpgmm


def plot_elbow(data, n_components,  title):
    wcss = []
    for i in range(1, n_components+1):
        kmeans = KMeans(n_clusters=i,
                        init='k-means++',
                        max_iter=300,
                        n_init=10,
                        random_state=0)
        kmeans.fit(data)
        wcss.append(kmeans.inertia_)

    plt.plot(range(1, n_components+1), wcss, '-.')
    plt.title(title)
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')  # WCSS stands for within cluster sum of squares
    plt.show()


def min_max_normalizer(data, col, val, inverse=False):

    min_max = data.describe().iloc[[3, 7], :].T
    min_max = min_max.loc[col, :].values
    if not inverse:
        return (val - min_max[0]) / (min_max[1] - min_max[0])
    else:
        return ((min_max[1] - min_max[0]) * val) + min_max[0]


def explain(model, n_components, dimension, aggregate=True, verbose=False):
    # model is made by standard_gmm function
    c = model.covariances_
    m = model.means_
    res = []
    for i in range(n_components):
        if verbose:
            print(f'Distribution {i+1}:')

        for f in range(dimension):

            sd = (c[i, f, f]**0.5)

            u = m[i, f]

            lower = get_limits(u, sd)[0]
            upper = get_limits(u, sd)[1]
            if verbose:
                print(
                    f'Feature {f + 1} is between {lower:.3} and {upper:.3}\n')
            res.append([i, f, u,  lower, upper])
    df = pd.DataFrame(res)
    df.columns = ['dist', 'feature', 'mean', 'lower', 'upper']
    if aggregate:
        df = df.groupby('feature').median().reset_index()
        del df['dist']
    return df


def get_data_ranges(target_names, feature_names, models, class_component):

    range_data = []

    for cl, t_name in zip(range(len(target_names)), target_names):
        results_ = explain(models[cl], class_component[cl], len(feature_names),
                           True, False)
        results_['class'] = t_name
        results_['feature_name'] = feature_names
        range_data.append(results_)

    return range_data


def get_permutation_importance(blackbox, X_test, y_test, feature_names,  random_state=42):
    result = permutation_importance(blackbox,
                                    X_test,
                                    y_test,
                                    n_repeats=10,
                                    random_state=random_state,
                                    n_jobs=2)

    forest_importances = pd.Series(result.importances_mean,
                                   index=feature_names)
    return forest_importances


def plot_importances(blackbox, X_test, y_test, feature_names, random_state=42):
    # Get the feature importances
    forest_importances = get_permutation_importance(
        blackbox, X_test, y_test, feature_names, random_state=random_state)
    
    # Take the absolute values and sort them in descending order
    sorted_importances = forest_importances.abs().sort_values(ascending=False)
    
    fig, ax = plt.subplots()
    sorted_importances.plot.bar(ax=ax)
    
    ax.set_title("Feature importances using permutation on full model")
    ax.set_ylabel("Mean accuracy decrease (absolute values)")
    
    min_lim, max_lim = plt.xlim()
    plt.hlines(0, min_lim, max_lim, colors='k')
    
    fig.tight_layout()
    plt.show()


def bic_aic_evaluation(data, max_component, random_state=42):

    # Range of number of components to try
    n_components_range = range(1, max_component)

    # Different covariance types
    covariance_types = ['full', 'tied', 'diag', 'spherical']

    # Dictionaries to store BIC and AIC values
    bics = {cov_type: [] for cov_type in covariance_types}
    aics = {cov_type: [] for cov_type in covariance_types}

    # Fit GMMs with different number of components and covariance types
    for cov_type in covariance_types:
        for n_components in n_components_range:
            gmm = mixture.GaussianMixture(
                n_components=n_components, covariance_type=cov_type, random_state=random_state)
            gmm.fit(data)
            bics[cov_type].append(gmm.bic(data))
            aics[cov_type].append(gmm.aic(data))

    # Plotting the BIC and AIC values for each covariance type
    plt.figure(figsize=(12, 8))

    for cov_type in covariance_types:
        plt.plot(n_components_range, bics[cov_type], label=f'BIC {cov_type}')
        plt.plot(n_components_range,
                 aics[cov_type], '--', label=f'AIC {cov_type}')

    plt.xlabel('Number of Components')
    plt.ylabel('BIC / AIC')
    plt.legend()
    plt.title('BIC and AIC for GMM with Different Covariance Types')
    plt.show()


def create_models(data, target_names, class_components):
    """
    data is the transformed (normalized) of X
    """
    models = []
    for t, n_component in zip(target_names, class_components):
        temp = data[data['pred'] == t].iloc[:, :-1].values
        gmm = standard_gmm(temp, n_component)
        models.append(gmm)
    return models


def explain_class_by_features(blackbox,
                              test_data,
                              X_test_orig,
                              X_test,
                              y_test,
                              target_names,
                              models,
                              class_components,
                              draw_misclassification=True):

    # create necessary dataframe

    # getting feature importance
    forest_importances = get_permutation_importance(blackbox, X_test_orig,
                                                    y_test, X_test.columns)
    imp = forest_importances.values
    imp_norm = [(x - min(imp)) / (max(imp) - min(imp)) for x in imp]

    # https://rgbcolorpicker.com/0-1
    data_colors = [(0.22, 0.69, 0.22), (0.416, 0.639, 1)]

    for cl, t_name, data_color in zip(range(len(target_names)), target_names,
                                      data_colors):
        # getting explanations
        results = explain(models[cl], class_components[cl],
                          len(X_test.columns), True, False)

        fig, ax = plt.subplots()
        for c, im, f_name in zip(range(len(X_test.columns)), imp_norm,
                                 X_test.columns):

            # normalized values
            min_val = results[results['feature'] == c]['lower'][c]
            max_val = results[results['feature'] == c]['upper'][c]

            # converting normalized range values to original values
            min_val_orig = min_max_normalizer(X_test_orig,
                                              f_name,
                                              min_val,
                                              inverse=True)
            max_val_orig = min_max_normalizer(X_test_orig,
                                              f_name,
                                              max_val,
                                              inverse=True)

            # original data
            min_data = X_test_orig.describe().iloc[[3, 7], :].T.loc[
                f_name, :]['min']
            max_data = X_test_orig.describe().iloc[[3, 7], :].T.loc[
                f_name, :]['max']

            if min_val < 0:
                min_val = 0
            if max_val > 1:
                max_val = 1

            # =======================================================================

            # grey background
            grey_bg = patches.Rectangle(
                (0, c),
                1,
                0.5,
                facecolor='black',
                alpha=0.1,
            )
            ax.add_patch(grey_bg)

            if im == 0:
                im = 0.1

            # =======================================================================

            # data range
            data_range = patches.Rectangle((min_val, c),
                                           max_val - min_val,
                                           0.5,
                                           edgecolor=(0, 0, 0, 0.3),
                                           facecolor=(*data_color, im),
                                           linewidth=1)
            ax.add_patch(data_range)

            # =======================================================================

            # mean value line
            mean_value = results[results['feature'] == c]['mean'][c]
            mean_val_orig = min_max_normalizer(X_test_orig,
                                               f_name,
                                               mean_value,
                                               inverse=True)

            plt.vlines(mean_value,
                       c - 0.1, ((c + 0.6)),
                       color='indigo',
                       alpha=0.5)

            plt.text(mean_value + 0.01,
                     c + 0.15,
                     f'{mean_val_orig:.1f}',
                     fontsize=7,
                     color='indigo',
                     alpha=0.9)
            # =======================================================================

            # data range labels
            if min_val > 0 and abs(min_val - mean_value) > 0.14:
                plt.text(min_val + 0.01,
                         c + 0.15,
                         f'{min_val_orig:.1f}',
                         fontsize=7)

            if max_val < 1 and abs(max_val - mean_value) > 0.14:
                plt.text(max_val - 0.04,
                         c + 0.15,
                         f'{max_val_orig:.1f}',
                         fontsize=7)
            # =======================================================================

            # data original labels
            plt.text(-0.13, c + 0.15, f'{min_data:.1f}', fontsize=9)
            plt.text(1.02, c + 0.15, f'{max_data:.1f}', fontsize=9)

            # =======================================================================

            # feature label
            feature_name = f_name
            # if len(feature_name) > 14:
            #    feature_name = feature_name[:15] + '...'
            plt.text(-0.7, c + 0.15, feature_name, weight='bold', fontsize=9)
            # =======================================================================
            # drawing miscalssifications
            if draw_misclassification:
                tempak = test_data[(test_data['pred_correct'] == 0) & (
                    test_data['class'] == t_name)][f_name].tolist()
                for i in tempak:

                    plt.scatter(i, c, c='r', marker='X', s=2)

        # min max labels
        plt.text(-0.13, c + 1., 'Min', fontsize=9, weight='bold')
        plt.text(1.02, c + 1., 'Max', fontsize=9, weight='bold')
        # =======================================================================

        # Set the aspect ratio to be equal
        # ax.set_aspect('equal')

        ax.set_xlim(-0.8, 1.2)
        ax.set_ylim(-0.5, len(X_test.columns) + 0.5)

        # Remove x and y ticks
        ax.set_xticks([])
        ax.set_yticks([])
        plt.title(t_name)

        plt.show()


def class_feature_min_max(blackbox, test_data, X_test, y_test, target_names,
                          models, class_components):
    res = []

    forest_importances = get_permutation_importance(blackbox, X_test, y_test,
                                                    X_test.columns)
    imp = forest_importances.values
    imp_norm = [(x - min(imp)) / (max(imp) - min(imp)) for x in imp]
    for cl, t_name in zip(range(len(target_names)), target_names):

        results = explain(models[cl], class_components[cl],
                          len(X_test.columns), True, False)

        class_data = test_data[test_data['pred'] == t_name].iloc[:, :-1]
        for c, im, f_name in zip(range(len(X_test.columns)), imp_norm,
                                 X_test.columns):

            # getting normalized values
            min_val = results[results['feature'] == c]['lower'][c]
            max_val = results[results['feature'] == c]['upper'][c]

            min_data = test_data.describe().iloc[[3, 7], :].T.loc[
                f_name, :]['min']
            max_data = test_data.describe().iloc[[3, 7], :].T.loc[
                f_name, :]['max']

            if min_val < min_data:
                min_val = min_data
            if max_val > max_data:
                max_val = max_data

            min_val_norm = min_max_normalizer(test_data, f_name, min_val)
            max_val_norm = min_max_normalizer(test_data, f_name, max_val)

            res.append([t_name, f_name, min_val_norm, max_val_norm])
    res = pd.DataFrame(res)
    res.columns = ['Label', 'Feature', 'min', 'max']

    return res


def joint_explanation_plot(selected_features,
                           blackbox,
                           test,
                           X_test_orig,
                           X_test,
                           y_test,
                           models,
                           class_components,
                           target_names,
                           analysis_type='misclassification'):

    fig, ax = plt.subplots()

    colors = [(1, 1, 0), (0, 0, 1)]

    res = class_feature_min_max(blackbox, test, X_test, y_test,
                                blackbox.classes_, models, class_components)

    for class_name, col in zip(target_names, colors):
        temp = res[res['Label'] == class_name].values

        data_range = patches.Rectangle((temp[0][2], temp[1][2]),
                                       temp[0][3] - temp[0][2],
                                       abs(temp[1][3] - temp[1][2]),
                                       edgecolor=(0, 0, 0, 0.3),
                                       facecolor=(*col, 0.2),
                                       linewidth=1)
        ax.add_patch(data_range)
        # plt.text(temp[0][2] + 0.01, temp[1][2] + 0.01, label)
    # ============================================================================
    # Adding points
    xx = X_test[selected_features[0]].values
    yy = X_test[selected_features[1]].values

    plt.scatter(xx, yy, c='k', s=1)
    # ============================================================================
    # Adding legend
    pppatches = [
        patches.Patch(color=color, label=class_name)
        for color, class_name in zip(colors, target_names)
    ]
    plt.legend(handles=pppatches)

    # ============================================================================
    # Adding analysis points
    if analysis_type == 'misclassification':

        # Adding misclassifications
        for i, correct in enumerate(test['pred_correct']):
            if not correct:
                plt.scatter(xx[i], yy[i], c='r', marker='X', s=2)
    elif analysis_type == 'confidence':

        for i, confident in enumerate(test['confident']):
            if not confident:
                plt.scatter(xx[i], yy[i], c='r', marker='X', s=2)
    # ============================================================================

    ax.set_aspect('equal')
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    plt.xlabel(selected_features[0])
    plt.ylabel(selected_features[1])
    if len(target_names) != len(blackbox.classes_):
        suptitle = f'Class Explanation: {target_names[0]}'
    else:
        suptitle = 'Joint Explanation - Multi-Class'
    plt.suptitle(suptitle)
    plt.title(analysis_type.title())

    # ============================================================================
    # Making Axis ticks
    new_tick_locations = np.linspace(0, 1, num=5)

    # Set new tick labels for x-axis
    min_v = min(X_test_orig[selected_features[0]].values)
    max_v = max(X_test_orig[selected_features[0]].values)
    new_tick_labels = np.linspace(min_v, max_v, num=5)
    new_tick_labels = [int(x) for x in new_tick_labels]
    ax.set_xticks(new_tick_locations)
    ax.set_xticklabels(new_tick_labels, rotation=0)
    # Set new tick labels for y-axis
    min_v = min(X_test_orig[selected_features[1]].values)
    max_v = max(X_test_orig[selected_features[1]].values)
    new_tick_labels = np.linspace(min_v, max_v, num=5)
    new_tick_labels = [int(x) for x in new_tick_labels]
    ax.set_yticks(new_tick_locations)
    ax.set_yticklabels(new_tick_labels, rotation=0)

    plt.show()


def density_plots(selected_features,
                  X_test_orig,
                  test,
                  class_components,
                  target_names):
    fig, ax = plt.subplots()
    cmaps = ['viridis', 'plasma']
    plt.scatter(test[selected_features].iloc[:, 0],
                test[selected_features].iloc[:, 1],
                s=5,
                alpha=0.2,
                c='k')

    for cl, class_name in enumerate(target_names):
        data = test[selected_features + ['pred']]
        data = data[data['pred'] == class_name]
        data = data.iloc[:, :2].values

        n_component = class_components[cl]

        # Fit the GMM
        gmm = mixture.GaussianMixture(n_components=n_component,
                                      covariance_type="full").fit(data)
        # Extract parameters
        means = gmm.means_
        covariances = gmm.covariances_
        weights = gmm.weights_

        # Create a grid
        x = np.linspace(data[:, 0].min(), data[:, 0].max(), num=100)
        y = np.linspace(data[:, 1].min(), data[:, 1].max(), num=100)
        X_grid, Y_grid = np.meshgrid(x, y)
        pos = np.empty(X_grid.shape + (2, ))
        pos[:, :, 0] = X_grid
        pos[:, :, 1] = Y_grid

        # Plot each component using a different cmap
        cmap = cmaps[cl % len(cmaps)]  # Select cmap
        for mean, covar in zip(means, covariances):
            rv = multivariate_normal(mean, covar)
            ax.contour(X_grid, Y_grid, rv.pdf(pos), levels=5, cmap=cmaps[cl])
    ax.set_aspect('equal')

    plt.xlabel(selected_features[0])
    plt.ylabel(selected_features[1])
    plt.title('Density Plots for GMM Components')

    # ============================================================================
    # Making Axis ticks
    new_tick_locations = np.linspace(0, 1, num=5)

    # Set new tick labels for x-axis
    min_v = min(X_test_orig[selected_features[0]].values)
    max_v = max(X_test_orig[selected_features[0]].values)
    new_tick_labels = np.linspace(min_v, max_v, num=5)
    new_tick_labels = [int(x) for x in new_tick_labels]
    ax.set_xticks(new_tick_locations)
    ax.set_xticklabels(new_tick_labels, rotation=0)
    # Set new tick labels for y-axis
    min_v = min(X_test_orig[selected_features[1]].values)
    max_v = max(X_test_orig[selected_features[1]].values)
    new_tick_labels = np.linspace(min_v, max_v, num=5)
    new_tick_labels = [int(x) for x in new_tick_labels]
    ax.set_yticks(new_tick_locations)
    ax.set_yticklabels(new_tick_labels, rotation=0)

    plt.show()


def explain_feature_by_class(blackbox, X_test_orig, X_test, y_test):
    plt.rcParams['figure.figsize'] = [15, 5]
    data_color = (0.22, 0.69, 0.22)  # https://rgbcolorpicker.com/0-1

    blackbox_importances = get_permutation_importance(blackbox, X_test_orig, y_test,
                                                      X_test.columns)
    imp = blackbox_importances.values
    imp_norm = [(x - min(imp)) / (max(imp) - min(imp)) for x in imp]

    for feature_ind, f_name in enumerate(selected_features):
        fig, ax = plt.subplots()

        for class_ind, class_name in enumerate(blackbox.classes_):

            c = feature_ind

            # getting explanations
            results = explain(models[class_ind], class_components[class_ind],
                              len(feature_names), True, False)

            confident_points = test[(test['pred'] == class_name)
                                    & (test['confident'] == 0)][f_name].tolist()
            for cp in confident_points:
                plt.scatter(cp, class_ind + 1.9, c='k', alpha=0.1)

            # ========================================================================
            # Adding FP & FN
            FN = test[(test['class'] == class_name)
                      & (test['pred'] != class_name)][f_name].tolist()

            for fane in FN:
                plt.scatter(fane, class_ind + 2.6, c='r', alpha=0.2)
            FP = test[(test['class'] != class_name)
                      & (test['pred'] == class_name)][f_name].tolist()

            for fapo in FP:
                plt.scatter(fapo, class_ind + 2.7, c='b', alpha=0.2)

            # ========================================================================
            # Adding grey background
            grey_bg = patches.Rectangle(
                (0, class_ind + 2),
                1,
                0.5,
                facecolor='black',
                alpha=0.1,
            )
            ax.add_patch(grey_bg)

            # ========================================================================
            # Getting start and end of each range box
            min_val = results[results['feature'] ==
                              feature_ind]['lower'][feature_ind]
            max_val = results[results['feature'] ==
                              feature_ind]['upper'][feature_ind]

            # print(f_name, min_val, max_val)

            # original data
            min_data = X_test_orig.describe().iloc[[3, 7], :].T.loc[
                f_name, :]['min']
            max_data = X_test_orig.describe().iloc[[3, 7], :].T.loc[
                f_name, :]['max']

            if min_val < 0:
                min_val = 0
            if max_val > 1:
                max_val = 1

            # converting normalized range values to original values
            min_val_orig = min_max_normalizer(X_test_orig,
                                              f_name,
                                              min_val,
                                              inverse=True)
            max_val_orig = min_max_normalizer(X_test_orig,
                                              f_name,
                                              max_val,
                                              inverse=True)
            # ========================================================================
            # Adding data range boxes
            data_range = patches.Rectangle((min_val, class_ind+2),
                                           max_val - min_val,
                                           0.5,
                                           edgecolor=(0, 0, 0, 0.8),
                                           facecolor=(*data_color, 0.5),
                                           linewidth=1)
            ax.add_patch(data_range)

            # ========================================================================
            # data range labels
            mean_value = results[results['feature'] ==
                                 feature_ind]['mean'][feature_ind]
            mean_val_orig = min_max_normalizer(X_test_orig,
                                               f_name,
                                               mean_value,
                                               inverse=True)

            if min_val > 0 and abs(min_val - mean_value) > 0.14:
                plt.text(min_val + 0.01,
                         class_ind + 2.22,
                         f'{min_val_orig:.1f}',
                         fontsize=7)

            if max_val < 1 and abs(max_val - mean_value) > 0.14:
                plt.text(max_val - 0.04,
                         class_ind + 2.22,
                         f'{max_val_orig:.1f}',
                         fontsize=7)
            # =======================================================================

            # data original labels
            plt.text(-0.05, class_ind + 2.22, f'{min_data:.1f}', fontsize=9)
            plt.text(1.015, class_ind + 2.22, f'{max_data:.1f}', fontsize=9)
            # ========================================================================

        # Set the aspect ratio to be equal
        # ax.set_aspect('equal')

        ax.set_xlim(-0.1, 1.1)
        ax.set_ylim(1.5, 4)

        # Remove x and y ticks
        ax.set_xticks([])
        ax.set_yticks([])
        plt.title(f_name)
        cols = ['g', 'k', 'r', 'b']
        labels = [
            'Prediction Range', 'Low confidence', 'False Negative',
            'False Positive'
        ]
        pppatches = [
            patches.Patch(color=color, label=label)
            for color, label in zip(cols, labels)
        ]

        plt.legend(handles=pppatches, loc='lower center', ncol=4)

        plt.show()


def prepare_data(dataset: str):
    """
    returns the X and y dataframes for the given dataset
    """
    dataset_code = {
        'adult': 2,
        'rice': 545,
        'mushroom': 73,
        'german_credit': 144,
        'obesity': 544,
        'contraceptive': 30,
        'nursery': 76,
        'car_evaluation': 19
    }
    assert dataset in dataset_code.keys(
    ), f'you can only choose one of the following datasets:\n{list(dataset_code.keys())}'
    data = fetch_ucirepo(id=dataset_code[dataset])

    X = data.data.features
    y = data.data.targets
    return X, y


def new_exp_by_class(
        blackbox,
        test_data,
        X_test_orig,
        X_test_trans,
        target_names,
        query_index,  # which record do you want to use as the query?
        feature_names,
        X_test_0,
        y_test_0,
        weighted=True,
        gen_num=1000,
        save_fig=True):
    
    import rpy2.robjects.packages as rpackages

    # List of required R packages
    required_packages = ['mvtnorm', 'readr', 'mclust', 'dplyr']

    # Function to check and install missing packages
    def install_missing_packages(packages):
        utils = rpackages.importr('utils')
        utils.chooseCRANmirror(ind=1)  # Select a CRAN mirror
        for package in packages:
            if not rpackages.isinstalled(package):
                print(f"Installing {package}...")
                utils.install_packages(package)
            else:
                # print(f"{package} is already installed.")
                pass

    # Install missing packages
    install_missing_packages(required_packages)
    # getting feature importance
    forest_importances = get_permutation_importance(blackbox, X_test_0,
                                                    y_test_0,
                                                    X_test_trans.columns)
    imp = forest_importances.values
    imp_norm = [(x - min(imp)) / (max(imp) - min(imp)) for x in imp]
    # ----------------------------------------------------------------------

    model_num = 0

    ordered_columns = list(forest_importances.sort_values().index)



    r_code = """
    # Required libraries
library(readr)
library(mclust)
library(dplyr)

suppressMessages({
  library(readr)
  library(mclust)
  library(dplyr)
})


# Function to generate synthetic data based on GMMs
generate_synthetic_data <- function(input_file, output_file, num_samples_per_class, K_max=10) {
  
suppressWarnings({

  # Step 1: Read the CSV file
  data <- read_csv(input_file)
  
  # Step 2: Ensure the target column exists and is the last column
  target_col <- colnames(data)[ncol(data)]
  if (target_col != "target") {
    stop("The last column must be 'target'.")
  }
  
  # Step 3: Split the data by target label
  unique_labels <- unique(data$target)
  synthetic_data <- data.frame()
  
  number_labels <- length(unique_labels)
  
  K_index <- 1:K_max
  mod_names <- mclust.options("emModelNames")
  
  BICs <- vector(mode = "list", length = number_labels)
  GMM_Fit <- vector(mode = "list", length = number_labels)
  clust <- vector(mode = "list", length = number_labels)
  mod_l <- vector(mode = "list", length = number_labels)
  
  # Creating the vector containing the number of mixture components
  # for each label.
  K_l <- numeric(number_labels)
  
  for (l in 1:number_labels) {
    
    BICs[[l]] <- data.frame(expand.grid(K_index, mod_names), BIC=NA)
    colnames(BICs[[l]]) <- c("K", "Model", "BIC")
    label <- unique_labels[l]
    
    
    # Subset data by each class label
    subset_data <- subset(data, target == label, select = -target)
    
    
    
    tt <- 0
    for(VSO in 1:length(mod_names)){
      for(K in K_index){
        tt <- tt+1
        
        # Step 4: Fit a GMM model to the subset data
        models_Fit_l <- 
          Mclust(subset_data, G = K, modelNames=mod_names[VSO], verbose=F)
        
        if(is.null(models_Fit_l)) break
        BICs[[l]]$BIC[tt] <- BIC(models_Fit_l)
      }
    }
    
    #Selecting the pair model+K minimizing the BIC criterion. 
    
    K_l[l] <- first(BICs[[l]][which(BICs[[l]]$BIC == min(BICs[[l]]$BIC, na.rm = T)),"K"])
    
    mod_l[l] <- 
      as.character(first(BICs[[l]][which(BICs[[l]]$BIC == min(BICs[[l]]$BIC, na.rm = T)),"Model"]))

    GMM_Fit[[l]] <- Mclust(subset_data, G = K_l[l], 
                           modelNames=mod_l[[l]], verbose=F)
    
    # Model-based clustering:
    clust[[l]] <-
      summary( GMM_Fit[[l]])$classification
  }
  
  
  
  # Step 5: Generate synthetic data points using the fitted GMM
  for(l in 1:number_labels){
    label <- unique_labels[l]
    generated_data <- data.frame()
    
    summ <- summary(GMM_Fit[[l]])
    K <- GMM_Fit[[l]]$G
    
    GMM_mean <- summ$mean
    GMM_var <- summ$variance
    
    p <- summ$pro
    
    num_points <- round(num_samples_per_class * p)
    
    for(k in 1:K){
      sampled_points <- mvtnorm::rmvnorm(num_points[k], 
                                  mean=GMM_mean[,k],
                                  sigma=GMM_var[,,k])
      
      generated_data <- rbind(generated_data, sampled_points)
    }
  
    
    # Add the target label back to the synthetic data
    generated_data <- as.data.frame(generated_data)
    generated_data$target <- label
    
    # Combine synthetic data for this label
    synthetic_data <- rbind(synthetic_data, generated_data)
  }
  
  # Step 6: Write the synthetic dataset to a new CSV file
  colnames(synthetic_data) <- c(colnames(subset_data), "target")
  write_csv(synthetic_data, output_file)
  
  return(paste("Synthetic data saved to", output_file))

  })
}


    """
    robjects.r(r_code)
    r_function = robjects.r['generate_synthetic_data']

    generated_data = r_function("../artifacts/input_data.csv", "../artifacts/synthetic_data.csv", gen_num) # the returned object is not used

   

    for cl, t_name in zip(range(len(target_names)), target_names):
        # getting explanations
        # results = explain(models[cl], class_components[cl],
        #                   len(X_test_trans.columns), True, False)

        fig, ax = plt.subplots()

        # for each feature
        for c, im, f_name in zip(range(len(X_test_trans.columns)), imp_norm,
                                 ordered_columns):
            # old_order = {k: i for i, k in enumerate(X_test_orig.columns)}
            # temp_c = old_order[f_name]

            # # getting lower and upper limits
            # min_val = results[results['feature'] == temp_c]['lower'][temp_c]
            # max_val = results[results['feature'] == temp_c]['upper'][temp_c]
            # # above values are normalized values

            # original data
            min_data = X_test_orig.describe().iloc[[3, 7], :].T.loc[
                f_name, :]['min']
            max_data = X_test_orig.describe().iloc[[3, 7], :].T.loc[
                f_name, :]['max']

            # if min_val < 0:
            #     min_val = 0
            # if max_val > 1:
            #     max_val = 1

            # =======================================================================

            # grey background
            grey_bg = patches.Rectangle(
                (0, c),
                1,
                0.5,
                facecolor='black',
                alpha=0.1,
            )
            ax.add_patch(grey_bg)

            if im == 0:
                im = 0.1

            # =======================================================================
            # data original labels
            plt.text(-0.13, c + 0.15, f'{min_data:.1f}', fontsize=9)
            plt.text(1.02, c + 0.15, f'{max_data:.1f}', fontsize=9)
            # =======================================================================
            # feature label
            feature_name = f_name
            plt.text(-0.7, c + 0.15, feature_name, weight='bold', fontsize=9)
            # =======================================================================

        # Drawing lines
        # using train data for lines
        # temp_data = test[test['pred'] == t_name].reset_index(drop=True)
        # gen_data.append(temp_data)

        # using generated data for lines

        
 
        generated_data = pd.read_csv('../artifacts/synthetic_data.csv')
        generated_data = generated_data[generated_data['target'] == t_name].reset_index(drop=True)

        # generated_data.columns = feature_names
        generated_data = generated_data[ordered_columns]  # ordering columns based on their importance

        # # temp save
        # _generated_data = generated_data.copy()
        # _generated_data.columns = ordered_columns
        # _generated_data.to_csv('data_check.csv', index=False)
        for i in range(len(generated_data)):
            data = [(x, y + 0.25) for x, y in zip(generated_data.loc[i, :].values,
                                                  range(len(feature_names)))]
            x, y = zip(*data)

            plt.plot(x, y, marker='o', markersize=1, color='k',
                     alpha=0.05)  # 'o' is for circle markers at points
            #plt.title("Line Plot of Points")
        # =======================================================================
        # Drawing median lines
        medians = generated_data.describe().loc['50%'].values
        data = [(x, y + 0.25)
                for x, y in zip(medians, range(len(feature_names)))]
        x, y = zip(*data)
        median_line = np.array(x)

        plt.plot(x,
                 y,
                 marker='o',
                 markersize=10,
                 color='r',
                 alpha=1,
                 markeredgecolor='k',
                 label=f'{t_name} Class Median')  # 'o' is for circle markers

        # min max labels
        plt.text(-0.13, c + 1., 'Min', fontsize=9, weight='bold')
        plt.text(1.02, c + 1., 'Max', fontsize=9, weight='bold')
        # =======================================================================
        # drawing query line
        data = [(x, y + 0.25) for x, y in zip(test_data.loc[query_index, :].values,
                                              range(len(feature_names)))]
        x, y = zip(*data)
        query_line = np.array(x)

        plt.plot(x,
                 y,
                 marker='o',
                 markersize=10,
                 color='yellow',
                 alpha=1,
                 linewidth=2,
                 markeredgecolor='k',
                 label='Query')

        # =======================================================================
        # Set the aspect ratio to be equal
        # ax.set_aspect('equal')

        ax.set_xlim(-0.8, 1.2)
        ax.set_ylim(-0.5, len(X_test_trans.columns) + 0.5)

        # Remove x and y ticks
        ax.set_xticks([])
        ax.set_yticks([])
        plt.title(t_name)

        # =======================================================================
        # calculating distance
        if weighted:

            # normalizing importance values
            min_val = min(imp_norm)
            max_val = max(imp_norm)

            weights = [(x - min_val) / (max_val - min_val) for x in imp_norm]

            dist = np.sqrt(np.sum(weights * (median_line - query_line)**2))
        else:
            dist = np.linalg.norm(median_line - query_line)
        print(f'Distance from median line: {dist}')

        model_num += 1
        plt.legend( loc='lower center', ncol=2)

        if save_fig:
            plt.savefig('new_explanation_by_class.png', dpi=300)
        else:
            plt.show()


def new_exp(
        blackbox,
        test_data,
        X_test_orig,
        X_test_trans,
        target_names,
        query_index,  # which record you want to use as the query?
        feature_names,
        X_test_0,
        y_test_0,
        weighted=True,
        gen_num=1000,
        save_fig=True):
    
    import rpy2.robjects.packages as rpackages

    # List of required R packages
    required_packages = ['mvtnorm', 'readr', 'mclust', 'dplyr']

    # Function to check and install missing packages
    def install_missing_packages(packages):
        utils = rpackages.importr('utils')
        utils.chooseCRANmirror(ind=1)  # Select a CRAN mirror
        for package in packages:
            if not rpackages.isinstalled(package):
                print(f"Installing {package}...")
                utils.install_packages(package)
            else:
                # print(f"{package} is already installed.")
                pass

    # Install missing packages
    install_missing_packages(required_packages)

    # create necessary dataframe

    # getting feature importance
    forest_importances = get_permutation_importance(blackbox, X_test_0,
                                                    y_test_0,
                                                    X_test_trans.columns)
    imp = forest_importances.values
    imp_norm = [(x - min(imp)) / (max(imp) - min(imp)) for x in imp]

    #https://rgbcolorpicker.com/0-1
    data_colors = [(0.22, 0.69, 0.22), (0.416, 0.639, 1)]

    gen_data = []

    model_num = 0
    line_colors = ['r', 'b']
    ordered_columns = list(forest_importances.sort_values().index)
    fig, ax = plt.subplots()



    r_code =  """
    # Required libraries
library(readr)
library(mclust)
library(dplyr)

suppressMessages({
  library(readr)
  library(mclust)
  library(dplyr)
})


# Function to generate synthetic data based on GMMs
generate_synthetic_data <- function(input_file, output_file, num_samples_per_class, K_max=10) {
  
suppressWarnings({

  # Step 1: Read the CSV file
  data <- read_csv(input_file)
  
  # Step 2: Ensure the target column exists and is the last column
  target_col <- colnames(data)[ncol(data)]
  if (target_col != "target") {
    stop("The last column must be 'target'.")
  }
  
  # Step 3: Split the data by target label
  unique_labels <- unique(data$target)
  synthetic_data <- data.frame()
  
  number_labels <- length(unique_labels)
  
  K_index <- 1:K_max
  mod_names <- mclust.options("emModelNames")
  
  BICs <- vector(mode = "list", length = number_labels)
  GMM_Fit <- vector(mode = "list", length = number_labels)
  clust <- vector(mode = "list", length = number_labels)
  mod_l <- vector(mode = "list", length = number_labels)
  
  # Creating the vector containing the number of mixture components
  # for each label.
  K_l <- numeric(number_labels)
  
  for (l in 1:number_labels) {
    
    BICs[[l]] <- data.frame(expand.grid(K_index, mod_names), BIC=NA)
    colnames(BICs[[l]]) <- c("K", "Model", "BIC")
    label <- unique_labels[l]
    
    
    # Subset data by each class label
    subset_data <- subset(data, target == label, select = -target)
    
    
    
    tt <- 0
    for(VSO in 1:length(mod_names)){
      for(K in K_index){
        tt <- tt+1
        
        # Step 4: Fit a GMM model to the subset data
        models_Fit_l <- 
          Mclust(subset_data, G = K, modelNames=mod_names[VSO], verbose=F)
        
        if(is.null(models_Fit_l)) break
        BICs[[l]]$BIC[tt] <- BIC(models_Fit_l)
      }
    }
    
    #Selecting the pair model+K minimizing the BIC criterion. 
    
    K_l[l] <- first(BICs[[l]][which(BICs[[l]]$BIC == min(BICs[[l]]$BIC, na.rm = T)),"K"])
    
    mod_l[l] <- 
      as.character(first(BICs[[l]][which(BICs[[l]]$BIC == min(BICs[[l]]$BIC, na.rm = T)),"Model"]))

    GMM_Fit[[l]] <- Mclust(subset_data, G = K_l[l], 
                           modelNames=mod_l[[l]], verbose=F)
    
    # Model-based clustering:
    clust[[l]] <-
      summary( GMM_Fit[[l]])$classification
  }
  
  
  
  # Step 5: Generate synthetic data points using the fitted GMM
  for(l in 1:number_labels){
    label <- unique_labels[l]
    generated_data <- data.frame()
    
    summ <- summary(GMM_Fit[[l]])
    K <- GMM_Fit[[l]]$G
    
    GMM_mean <- summ$mean
    GMM_var <- summ$variance
    
    p <- summ$pro
    
    num_points <- round(num_samples_per_class * p)
    
    for(k in 1:K){
      sampled_points <- mvtnorm::rmvnorm(num_points[k], 
                                  mean=GMM_mean[,k],
                                  sigma=GMM_var[,,k])
      
      generated_data <- rbind(generated_data, sampled_points)
    }
  
    
    # Add the target label back to the synthetic data
    generated_data <- as.data.frame(generated_data)
    generated_data$target <- label
    
    # Combine synthetic data for this label
    synthetic_data <- rbind(synthetic_data, generated_data)
  }
  
  # Step 6: Write the synthetic dataset to a new CSV file
  colnames(synthetic_data) <- c(colnames(subset_data), "target")
  write_csv(synthetic_data, output_file)
  
  return(paste("Synthetic data saved to", output_file))

  })
}
    """
    robjects.r(r_code)
    r_function = robjects.r['generate_synthetic_data']

    generated_data = r_function("../artifacts/input_data.csv", "../artifacts/synthetic_data.csv", gen_num)

    pass_num = 1
    # label level
    med_lines = []
    vals_std = []
    gen_data = []
    for cl, t_name, data_color, line_color in zip(range(len(target_names)),
                                                  target_names, data_colors,
                                                  line_colors):
        # getting explanations


        # feature level
        for c, im, f_name in zip(range(len(X_test_trans.columns)), imp_norm,
                                 ordered_columns):
            # old_order = {k: i for i, k in enumerate(X_test_orig.columns)}
            # temp_c = old_order[f_name]

            # normalized values
            # min_val = results[results['feature'] == temp_c]['lower'][temp_c]
            # max_val = results[results['feature'] == temp_c]['upper'][temp_c]

      
            # original data
            min_data = X_test_orig.describe().iloc[[3, 7], :].T.loc[
                f_name, :]['min']
            max_data = X_test_orig.describe().iloc[[3, 7], :].T.loc[
                f_name, :]['max']

            
            if pass_num == 1:

                # grey background
                grey_bg = patches.Rectangle(
                    (0, c),
                    1,
                    0.5,
                    facecolor='black',
                    alpha=0.1,
                )
                ax.add_patch(grey_bg)

                if im == 0:
                    im = 0.1

                #=======================================================================
                # data original labels
                plt.text(-0.13, c + 0.15, f'{min_data:.1f}', fontsize=9)
                plt.text(1.02, c + 0.15, f'{max_data:.1f}', fontsize=9)
                #=======================================================================
                # feature label
                feature_name = f_name
                plt.text(-0.7,
                         c + 0.15,
                         feature_name,
                         weight='bold',
                         fontsize=9)
                #=======================================================================

        # Drawing lines

        generated_data = pd.read_csv('../artifacts/synthetic_data.csv')
        generated_data = generated_data[generated_data['target'] == t_name].reset_index(drop=True)
        # generated_data.columns = feature_names
        generated_data = generated_data[
            ordered_columns]  # ordering columns based on their importance

        gen_data.append(generated_data)
        for i in range(len(generated_data)):
            data = [(x, y + 0.25) for x, y in zip(
                generated_data.loc[i, :].values, range(len(feature_names)))]
            x, y = zip(*data)

            plt.plot(x,
                     y,
                     marker='o',
                     markersize=1,
                     color=line_color,
                     alpha=0.05)  # 'o' is for circle markers at points
            plt.title("Line Plot of Points")
        #=======================================================================
        # Drawing median lines
        medians = generated_data.describe().loc['50%'].values
        data = [(x, y + 0.25)
                for x, y in zip(medians, range(len(feature_names)))]
        x, y = zip(*data)
        median_line = np.array(x)

        vals_std.append(np.std(x))

        # plot starts from the lowest point!
        plt.plot(
            x,
            y,
            marker='o',
            markersize=10,
            #color=line_color,
            color='k',
            alpha=1,
            markeredgecolor='k')  # 'o' is for circle markers

        plt.scatter(x, y, s=40, color=line_color, alpha=1, zorder=10,
            label=f'{t_name} Class Median')

        med_lines.append(x)
        # min max labels
        plt.text(-0.13, c + 1., 'Min', fontsize=9, weight='bold')
        plt.text(1.02, c + 1., 'Max', fontsize=9, weight='bold')
        #=======================================================================
        # drawing query line
        data = [(x, y + 0.25) for x, y in zip(test_data.loc[query_index, :].values,
                                              range(len(feature_names)))]
        x, y = zip(*data)
        query_line = np.array(x)
        # to prevnet Query from being repeated in the legend
        if model_num == 0:
            label='Query'
        else:
            label='_nolegend_'
        plt.plot(x,
                 y,
                 marker='o',
                 markersize=10,
                 color='yellow',
                 alpha=1,
                 linewidth=2,
                 zorder=11,
                 markeredgecolor='k',
                 label=label)

        #=======================================================================
        # Set the aspect ratio to be equal
        #ax.set_aspect('equal')

        ax.set_xlim(-0.8, 1.2)
        ax.set_ylim(-0.5, len(X_test_trans.columns) + 0.5)

        # Remove x and y ticks
        ax.set_xticks([])
        ax.set_yticks([])
        #plt.title(t_name)

        #=======================================================================
        # calculating distance
        if weighted:

            # normalizing importance values
            min_val = min(imp_norm)
            max_val = max(imp_norm)

            weights = [(x - min_val) / (max_val - min_val) for x in imp_norm]

            dist = np.sqrt(np.sum(weights * (median_line - query_line)**2))
        else:
            dist = np.linalg.norm(median_line - query_line)
        print(f'Distance from median line: {dist}')

        model_num += 1
        pass_num += 1

        plt.legend( loc='lower center', ncol=4)
        if save_fig:
            plt.savefig('new_explanation.png', dpi=300)
        else:
            plt.show()


    



def col_2_str(data, col_list: list):
    """
    Returns a copy of the given dataframe in which chosen
    columns are turned to categorial values
    """
    for col in col_list:
        data[col] = data[col].astype(str)
    return data


def encode_dataset(data, encoder='rankhot'):
    """
    Returns a copy of the given datafarame in which categorical columns
    are encoded using RankHot encoder
    """
    import category_encoders as ce
    
    valid_encoders = {'rankhot': ce.RankHotEncoder()}
    assert encoder in ['rankhot'], f'Encoder should be in {valid_encoders}'
    
    
    encoder_object = valid_encoders[encoder]
    data = encoder_object.fit_transform(data)
    
    return data


def train_classifier(classifier_name,
                     X,
                     y,
                     target_name,
                     random_state=42,
                     **classifier_params):
    """
    Trains the given classifier, passed as a string, on the provided data.

    Parameters:
    - classifier_name: A string representing the scikit-learn classifier class name.
    - X: The feature matrix.
    - y: The target variable.
    - target_name: The column name of the target variable.
    - random_state: The random seed for reproducibility.
    - classifier_params: Additional keyword arguments for classifier initialization.

    Returns:
    - classifier: The trained classifier.
    - X_train, X_test, y_train, y_test: The split training and testing sets.
    - feature_names: The names of the features (columns of X).
    - target_names: The unique target names.
    """

    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neural_network import MLPClassifier

    # Dictionary of available classifiers
    available_classifiers = {
        'RandomForestClassifier': RandomForestClassifier,
        'GradientBoostingClassifier': GradientBoostingClassifier,
        'AdaBoostClassifier': AdaBoostClassifier,
        'SVC': SVC,
        'LogisticRegression': LogisticRegression,
        'RidgeClassifier': RidgeClassifier,
        'KNeighborsClassifier': KNeighborsClassifier,
        'DecisionTreeClassifier': DecisionTreeClassifier,
        'GaussianNB': GaussianNB,
        'MLPClassifier': MLPClassifier
    }

    # Check if the classifier name is valid
    if classifier_name not in available_classifiers:
        raise ValueError(
            f"Classifier '{classifier_name}' is not available. Choose from {list(available_classifiers.keys())}"
        )

    # Instantiate the classifier dynamically
    classifier = available_classifiers[classifier_name](
        random_state=random_state, **classifier_params)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, random_state=random_state)

    # Train the classifier
    classifier.fit(X_train, y_train)

    # Get feature names and target names
    feature_names = X.columns if hasattr(X, 'columns') else None
    target_names = y[target_name].astype(str).unique().tolist()

    return classifier, X_train, X_test, y_train, y_test, feature_names, target_names


def save_dataframe(X: pd.DataFrame, y: pd.DataFrame, name: str):
    """
    Saves two DataFrames, X and y, as CSV files. 
    X is saved as 'name_X.csv' and y is saved as 'y_name.csv'.
    
    :param X: DataFrame to be saved as 'name_X.csv'
    :param y: DataFrame to be saved as 'y_name.csv'
    :param name: The base name used for the file names.
    """
    X.to_csv(f'../data/{name}_X.csv', index=False)
    y.to_csv(f'../data/{name}_y.csv', index=False)