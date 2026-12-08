"""
Group-level statistical testing utilities for neuroimaging analysis.
"""

import numpy as np
from nilearn.image import smooth_img, math_img, new_img_like
from nilearn.maskers import NiftiMasker
from nilearn.glm import threshold_stats_img
from scipy.stats import ttest_1samp, t as tdist, norm




def group_level_1sample_ttest(
    stat_imgs,
    popmean=0,
    mask_img=None,
    fwhm=6,
    alpha=0.05,
    height_control='fdr',
    cluster_threshold=10,
    two_sided=False,
    verbose=True
):
    """
    Perform group-level one-sample t-test on neuroimaging data.
    
    This function smooths individual statistical maps, performs voxelwise one-sample
    t-tests against a population mean, applies multiple comparisons correction, and
    returns a binary significance mask for thresholding group average maps.
    
    Parameters
    ----------
    stat_imgs : list of Niimg-like
        List of individual statistical maps (one per subject), e.g., R² maps or
        correlation maps from encoding models.
    popmean : float, default=0
        Value against which to perform the one-sample t-test. Use 0 to test whether
        effects are greater than zero, or another value (e.g., 0.5 for accuracy maps)
        to test against chance level.
    mask_img : Niimg-like, optional
        Brain mask image defining voxels to analyze. If None, uses the non-zero 
        voxels from the first image.
    fwhm : float, default=6
        Full-width at half-maximum for Gaussian smoothing kernel (in mm).
        Set to None or 0 to skip smoothing.
    alpha : float, default=0.05
        Significance threshold for multiple comparisons correction.
    height_control : str, default='fdr'
        Method for multiple comparisons correction. Options: 'fdr' (false discovery 
        rate), 'bonferroni', or 'fpr' (false positive rate).
    cluster_threshold : int, default=10
        Minimum cluster size in voxels. Clusters smaller than this are removed.
    two_sided : bool, default=False
        Whether to perform two-sided test. If False, performs one-sided test
        (tests whether values are greater than popmean).
    verbose : bool, default=True
        Whether to print progress and results.
    
    Returns
    -------
    results : dict
        Dictionary containing:
        - 'significance_mask': Binary mask (Nifti1Image) indicating significant voxels.
          Use this to mask group average maps for visualization.
        - 'thresholded_t_map': Thresholded t-statistic map (Nifti1Image) showing 
          t-values only for significant voxels (zeros elsewhere).
        - tthreshold : The voxel-level threshold used actually (returned by nilearn.glm.threshold_stats_img)

          
    """
    
    # Validate inputs
    if len(stat_imgs) < 2:
        raise ValueError(f"Need at least 2 images for group analysis, got {len(stat_imgs)}")
    
    # Step 1: Smooth individual maps
    if fwhm and fwhm > 0:
        if verbose:
            print(f"Smoothing {len(stat_imgs)} images with FWHM={fwhm}mm...")
        smoothed_imgs = [smooth_img(img, fwhm=fwhm) for img in stat_imgs]
    else:
        if verbose:
            print(f"Skipping smoothing (fwhm={fwhm})...")
        smoothed_imgs = stat_imgs
    
    # Step 2: Mask and vectorize
    if verbose:
        print("Masking and vectorizing data...")
    
    masker = NiftiMasker(mask_img=mask_img).fit()
    group_data = np.vstack([masker.transform(img) for img in smoothed_imgs])
    group_data = np.nan_to_num(group_data, nan=0.0)
    
    if verbose:
        print(f"Data shape: {group_data.shape} (subjects x voxels)")
        print(f"Testing against population mean: {popmean}")
        print(f"Sample mean: {np.mean(group_data):.4f}")
        print(f"Sample std: {np.std(group_data):.4f}")
    
    # Step 3: Voxelwise one-sample t-test
    if verbose:
        print("Performing voxelwise one-sample t-test...")
    
    t_vals, p_vals = ttest_1samp(group_data, popmean=popmean, axis=0)
    t_map_img = masker.inverse_transform(t_vals)
    df = group_data.shape[0] - 1


    

    # Step 3b: Convert t to z via the t(df) p-values, since
    # threshold_stats_img assumes the input map is in z units
    if two_sided:
        p_t = 2 * tdist.sf(np.abs(t_vals), df)
        z_vals = np.sign(t_vals) * norm.isf(p_t / 2)
    else:
        p_t = tdist.sf(t_vals, df)
        z_vals = norm.isf(p_t)
    z_vals = np.nan_to_num(z_vals, nan=0.0, posinf=40.0, neginf=-40.0)
    z_map_img = masker.inverse_transform(z_vals)

    

    # Step 4: Multiple comparisons correction (on the z-map)
    if verbose:
        print(f"Applying {height_control.upper()} correction (alpha={alpha})...")
    
    thresholded_z_map, z_threshold = threshold_stats_img(
        stat_img=z_map_img,
        mask_img=mask_img,
        alpha=alpha,
        height_control=height_control,
        cluster_threshold=cluster_threshold,
        two_sided=two_sided
    )
    
    # Put t-values back in surviving voxels; express the threshold in t units
    sig = thresholded_z_map.get_fdata() != 0
    thresholded_map = new_img_like(t_map_img, np.where(sig, t_map_img.get_fdata(), 0))
    if np.isfinite(z_threshold):
        p_thr = norm.sf(z_threshold)        # one-tailed p at the z cutoff
        t_threshold = tdist.isf(p_thr, df)  # same tail probability under t(df)
    else:
        t_threshold = np.inf
    
    n_sig_voxels = int(sig.sum())




    # Step 5: Create binary significance mask
    significance_mask = math_img("img != 0", img=thresholded_map)

    
    if verbose:
        print(f"Voxel-level threshold (t-value): {t_threshold:.2f}")
        print(f"Number of significant voxels: {n_sig_voxels}")
        if n_sig_voxels == 0:
            print("Warning: No significant voxels found. Consider:")
            print("  - Using a less conservative correction method")
            print("  - Increasing alpha threshold")
            print("  - Checking if input maps have sufficient signal")
    
    # Prepare results dictionary
    results = {
        'significance_mask': significance_mask,
        'thresholded_t_map': thresholded_map,
        'tthreshold': t_threshold,
        't_map': t_map_img
    }

    return results


def calculate_contrast_coeffs(group_coeffs, feature_spaces_to_compare):
    """
    Compute contrast of coefficients between two feature spaces across subjects.
    No masking applied - all voxels are used. Masking should be done outside the function if needed.

    Parameters
    ----------
    group_coeffs : list of dict
        List of length n_subjects. Each element is a dictionary where:
        - keys are feature names 
        - values are NiftiImages of the corresponding coefficients
    feature_spaces_to_compare : list of str
        List of exactly two feature space names to compare (e.g., ['object_features', 'target_features']).
        The contrast will be computed as: first space - second space.

    Returns
    -------
    average_contrast_coeffs_img : NiftiImage
        Group average contrast map
    group_contrast_coeffs : list of NiftiImage
        Individual subject contrast maps
        
    Raises
    ------
    ValueError
        If feature_spaces_to_compare doesn't contain exactly 2 feature spaces
        If any specified feature space has no corresponding features
    """
    # Import here to avoid circular dependency
    from .nilearn_utils import average_list_of_imgs
    
    # Input validation
    if len(feature_spaces_to_compare) != 2:
        raise ValueError("Must specify exactly 2 feature spaces to compare")
        
    if len(group_coeffs) == 0:
        raise ValueError("group_coeffs is empty")

    # Extract prefixes for each feature space (e.g., 'object_', 'target_')
    feature_spaces_prefixes = [f"{i.split('_')[0]}_" for i in feature_spaces_to_compare]
    print('Computing contrast between feature spaces with prefixes:', feature_spaces_prefixes)

    group_contrast_coeffs = []  # List to store each subject's contrast map
    
    for subj_coeffs in group_coeffs:
        # Get all feature names for this subject
        feats_legend = list(subj_coeffs.keys())

        # Get feature names for each space
        feature_spaces_allfeatnames = [
            [i for i in feats_legend if i.startswith(prefix)] 
            for prefix in feature_spaces_prefixes
        ]

        # Check we found features for both spaces
        if not all(len(features) > 0 for features in feature_spaces_allfeatnames):
            raise ValueError(
                f"No features found for one or more spaces. "
                f"Features found: {[len(f) for f in feature_spaces_allfeatnames]}"
            )

        # Get average coefficient maps for each feature space
        coeffs_imgs = []
        for featnames in feature_spaces_allfeatnames:
            space_coeffs_imgs = [subj_coeffs[feat_name] for feat_name in featnames]
            space_avg_img = average_list_of_imgs(space_coeffs_imgs)
            coeffs_imgs.append(space_avg_img)

        # Calculate contrast
        contrast_coeffs_img = math_img(
            'img1 - img2',
            img1=coeffs_imgs[0],
            img2=coeffs_imgs[1]
        )
        group_contrast_coeffs.append(contrast_coeffs_img)

    # Calculate group average
    average_contrast_coeffs_img = average_list_of_imgs(group_contrast_coeffs)

    return average_contrast_coeffs_img, group_contrast_coeffs


def calculate_contrast_coeffs_from_featurelists(group_coeffs, features_to_compare):
    """
    Compute contrast of coefficients between two sets of features across subjects.
    No masking applied - all voxels are used. Masking should be done outside the function if needed.

    Parameters
    ----------
    group_coeffs : list of dict
        List of length n_subjects. Each element is a dictionary where:
        - keys are feature names 
        - values are NiftiImages of the corresponding coefficients
    features_to_compare : list of list of str
        List of exactly two lists, each containing feature names (from feats_legend).
        The contrast will be computed as: mean(features_to_compare[0]) - mean(features_to_compare[1])

    Returns
    -------
    average_contrast_coeffs_img : NiftiImage
        Group average contrast map
    group_contrast_coeffs : list of NiftiImage
        Individual subject contrast maps

    Raises
    ------
    ValueError
        If features_to_compare doesn't contain exactly 2 lists
        If any specified feature list has no corresponding features
    """
    # Import here to avoid circular dependency
    from .nilearn_utils import average_list_of_imgs
    
    if len(features_to_compare) != 2:
        raise ValueError("Must specify exactly 2 feature lists to compare")
    if len(group_coeffs) == 0:
        raise ValueError("group_coeffs is empty")

    group_contrast_coeffs = []
    for subj_coeffs in group_coeffs:
        feats_legend = list(subj_coeffs.keys())

        # For each feature list, get the images for those features
        feature_imgs = []
        for feature_list in features_to_compare:
            # Check all features exist
            missing = [f for f in feature_list if f not in feats_legend]
            if missing:
                raise ValueError(f"Features not found in subject: {missing}")
            imgs = [subj_coeffs[f] for f in feature_list]
            avg_img = average_list_of_imgs(imgs)
            feature_imgs.append(avg_img)

        # Contrast: mean of first list minus mean of second list
        contrast_coeffs_img = math_img(
            'img1 - img2',
            img1=feature_imgs[0],
            img2=feature_imgs[1]
        )
        group_contrast_coeffs.append(contrast_coeffs_img)

    average_contrast_coeffs_img = average_list_of_imgs(group_contrast_coeffs)
    return average_contrast_coeffs_img, group_contrast_coeffs




# ---------------------------------------------------------------------------
# Bayes factors: JZS prior (Rouder et al., 2009), Cauchy scale r
# ---------------------------------------------------------------------------
import warnings
from scipy import integrate
from scipy.stats import nct, cauchy


def jzs_bayes_factor(t, n, r=0.707, alternative='two-sided'):
    """
    JZS Bayes factor for a one-sample (or paired) t-test.

    two-sided : BF10 (pingouin's implementation of Rouder et al., 2009)
    'greater' : BF+0 = BF10 * P(delta > 0 | data) / P(delta > 0), with a half-Cauchy prior
    'less'    : BF-0, analogously
    """
    import pingouin as pg
    t = float(t)
    if not np.isfinite(t):
        return np.nan
    bf10 = float(pg.bayesfactor_ttest(t, nx=n, r=r))
    if alternative == 'two-sided':
        return bf10

    # Posterior mass of delta > 0. Beyond |t| > 8 it is 0 or 1 to within 1e-4
    # (and the noncentral-t density becomes numerically unstable there).
    if abs(t) > 8:
        p_pos = 1.0 if t > 0 else 0.0
    else:
        df, sq = n - 1, np.sqrt(n)
        f = lambda d: nct.pdf(t, df, d * sq) * cauchy.pdf(d, 0, r)
        lo, hi = (t - 30) / sq, (t + 30) / sq   # likelihood is negligible outside this window
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            a = integrate.quad(f, max(lo, 0), max(hi, 0), limit=200)[0] if hi > 0 else 0.0
            b = integrate.quad(f, min(lo, 0), min(hi, 0), limit=200)[0] if lo < 0 else 0.0
        p_pos = a / (a + b)

    p = p_pos if alternative == 'greater' else 1 - p_pos
    return 2 * bf10 * p


def bayes_factor_map(t_map_img, n, mask_img, r=0.707, alternative='two-sided', n_grid=2000):
    """
    Convert a group t-map into a voxelwise log10 Bayes factor map.
    The BF depends only on t and n, so it is evaluated on a fine grid of t-values
    and interpolated (exact to within grid resolution, and fast).
    Returns a Nifti image of log10(BF) within mask_img.
    """
    masker = NiftiMasker(mask_img=mask_img).fit()
    t_vals = masker.transform(t_map_img).ravel()
    finite = np.isfinite(t_vals)

    grid = np.linspace(t_vals[finite].min(), t_vals[finite].max(), n_grid)
    bf_grid = np.array([jzs_bayes_factor(tv, n, r=r, alternative=alternative) for tv in grid])
    log_bf_grid = np.log10(np.clip(bf_grid, 1e-12, None))

    log_bf = np.full(t_vals.shape, np.nan)
    log_bf[finite] = np.interp(t_vals[finite], grid, log_bf_grid)
    return masker.inverse_transform(log_bf)