'''
Functions to generate corner plots.

Contributions from:
    
Johannes Buchner [PyMultiNest] (C) 2013-2019
Josh Speagle [Dynesty] (MIT licensed)
Ryan MacDonald [POSEIDON modifications] (2021-2025)

'''

from __future__ import absolute_import, unicode_literals, print_function, division

import numpy
import logging
import types
import math
import colorsys
import pymultinest
import numpy as np
from mpi4py import MPI
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator
from matplotlib.colors import LinearSegmentedColormap, colorConverter
from matplotlib.ticker import ScalarFormatter
from scipy.ndimage import gaussian_filter as norm_kde

from POSEIDON.utility import generate_latex_param_names, round_sig_figs
from POSEIDON.constants import R_J

try:
    str_type = types.StringTypes
    float_type = types.FloatType
    int_type = types.IntType
except:
    str_type = str
    float_type = float
    int_type = int

SQRTEPS = math.sqrt(float(np.finfo(np.float64).eps))

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

# Global dictionary to store maximum histogram values for each parameter
global_max_hist_values = {}

# Global theme dictionaries for dark/light mode plotting
dark_theme = {
    'fig_colour':        'black',
    'text_colour':       'white',
    'ax_edge_colour':    'white',
    'tick_colour':       'white',
}

light_theme = {
    'fig_colour':        'white',
    'text_colour':       'black',
    'ax_edge_colour':    'black',
    'tick_colour':       'black',
}


def scale_lightness(colour_name, scale):
    ''' 
    Scale the lightness of a colour by the given factor.
    
    Args:
        colour_name (str): 
            The name of the colour to be scaled, in matplotlib colour format.
        scale (float): 
            The factor by which to scale the lightness of the colour (< 1 makes
            the colour darker).
    
    Returns:
        tuple: 
            A tuple containing the RGB values of the scaled colour.
    '''
    
    # Convert colour name to RBG value
    rgb = matplotlib.colors.ColorConverter.to_rgb(colour_name)
    
    # Convert RGB to HLS
    h, l, s = colorsys.rgb_to_hls(*rgb)
    
    # Manipulate h, l, s values and return as RGB
    return colorsys.hls_to_rgb(h, min(1, l * scale), s = s)


def _quantile(x, q, weights=None):
    '''
    Compute (weighted) quantiles from an input set of samples.

    Args:
        x (np.array of float):
            Input samples.
        q (np.array of float): 
            The list of quantiles to compute (ranging from 0 to 1).
        weights (np.array of float):
            The associated weight from each sample.
    
    Returns:
        quantiles (np.array of float):
            The weighted sample quantiles computed at 'q'.
    
    '''

    # Initial check
    x = np.atleast_1d(x)
    q = np.atleast_1d(q)

    # Quantile check
    if np.any(q < 0.0) or np.any(q > 1.0):
        raise ValueError("Quantiles must be between 0. and 1.")

    # If no weights provided, this simply calls 'np.percentile'
    if weights is None:

        return np.percentile(x, list(100.0 * q))

    # If weights are provided, compute the weighted quantiles
    else:
        weights = np.atleast_1d(weights)
        if len(x) != len(weights):
            raise ValueError("Dimension mismatch: len(weights) != len(x).")
        idx = np.argsort(x)              # Sort samples
        sw = weights[idx]                # Sort weights
        cdf = np.cumsum(sw)[:-1]         # Compute CDF
        cdf /= cdf[-1]                   # Normalise CDF
        cdf = np.append(0, cdf)          # Ensure proper span
        quantiles = np.interp(q, cdf, x[idx]).tolist()

        return quantiles


def resample_equal(samples, weights, rstate=None):
    '''
    Resample a new set of points from the weighted set of inputs, such that 
    they all have equal weight.

    Each input sample appears in the output array either
    'floor(weights[i] * nsamples)' or 'ceil(weights[i] * nsamples)' times,
    with 'floor' or 'ceil' randomly selected (weighted by proximity).

    Note: implements the systematic resampling method described in Hol, Schon, 
          and Gustafsson (2006): doi:10.1109/NSSPW.2006.4378824.

    Args:
        samples (np.array of float):
            Set of unequally weighted samples.
        weights (np.array of float):
            Corresponding weight of each sample.
        rstate (np.random.RandomState):
            Numpy 'RandomState' instance.
    
    Returns:
        equal_weight_samples (np.array of float):
            New set of samples with equal weights.
    
    '''

    if rstate is None:
        rstate = np.random

    if abs(np.sum(weights) - 1.) > SQRTEPS:  # same tol as in np.random.choice.
        raise ValueError("Weights do not sum to 1.")

    # Make N subdivisions and choose positions with a consistent random offset.
    nsamples = len(weights)
    positions = (rstate.random() + np.arange(nsamples)) / nsamples

    # Resample the data.
    idx = np.zeros(nsamples, dtype=np.int64)
    cumulative_sum = np.cumsum(weights)
    i, j = 0, 0
    while i < nsamples:
        if positions[i] < cumulative_sum[j]:
            idx[i] = j
            i += 1
        else:
            j += 1

    return samples[idx]


def _hist2d(x, y, smooth=0.02, span=None, weights=None, levels=None,
            ax=None, colour='gray', plot_datapoints=False, plot_density=True,
            plot_contours=True, no_fill_contours=False, fill_contours=True,
            contour_kwargs=None, contourf_kwargs=None, data_kwargs=None,
            alpha=1.0,
            **kwargs):
    '''
    Internal function called by the 'cornerplot' function to generate a 2D 
    histogram / contour of samples.

    Args:
        x (np.array of float):
            Sample positions in the first dimension.
        y (np.array of float):
            Sample positions in the second dimension.
        smooth (float):
            Gaussian smoothing factor for 2D contours.
        span (list of tuples or float):
            A list where each element is either a length-2 tuple containing
            lower and upper bounds or a float from `(0., 1.]` giving the
            fraction of (weighted) samples to include. If a fraction is provided,
            the bounds are chosen to be equal-tailed. If not specified, defaults 
            to +/- 5σ range. Example: span = [(0., 10.), 0.95, (5., 6.)].
        weights (np.array of float):
            Weights associated with the samples.
        levels (np.array of float):
            The contour levels to draw. Default are [1σ, 2σ, 3σ].
        ax (matplotlib axis object):
            A matplotlib axis instance on which to add the 2-D histogram.
            If not provided, a figure will be generated.
        colour (str):
            The matplotlib-style colour used to draw lines, colour cells,
            and contours. Default is 'gray'.
        plot_datapoints (bool):
            Whether to plot the individual data points. Default is False.
        plot_density (bool):
            Whether to draw the density colourmap. Default is True.
        plot_contours (bool):
            Whether to draw the contours. Default is True.
        no_fill_contours (bool):
            Whether to add absolutely no filling to the contours. This differs
            from 'fill_contours = False', which still adds a white fill at the
            densest points. Default is False.
        fill_contours (bool):
            Whether to fill the contours. Default is True.
        contour_kwargs (dict):
            Any additional keyword arguments to pass to the 'contour' method.
        contourf_kwargs (dict):
            Any additional keyword arguments to pass to the 'contourf' method.
        data_kwargs (dict):
            Any additional keyword arguments to pass to the 'plot' method when
            adding the individual data points.
        alpha (float):
            Transparency for the 2D density and contours.
    
    Returns:
        None.
    
    '''

    if ax is None:
        ax = plt.gca()

    # Determine plotting bounds
    data = [x, y]
    if span is None:
        span = [0.999999426697 for i in range(2)]
    span = list(span)
    if len(span) != 2:
        raise ValueError("Dimension mismatch between samples and span.")
    for i, _ in enumerate(span):
        try:
            xmin, xmax = span[i]
        except:
            q = [0.5 - 0.5 * span[i], 0.5 + 0.5 * span[i]]
            span[i] = _quantile(data[i], q, weights=weights)

    # The default "sigma" contour levels
    if levels is None:
        levels = 1.0 - np.exp(-0.5 * np.arange(0.5, 2.1, 0.5) ** 2)

    # Color map for the density plot, over-plotted to indicate the
    # density of the points near the centre
    rgba_colour = colorConverter.to_rgba(colour)
    density_colour = (*rgba_colour[:3], alpha)
    density_cmap = LinearSegmentedColormap.from_list(
        "density_cmap", [density_colour, (1, 1, 1, 0)])

    # Color map used to hide the points at the high density areas
    white_cmap = LinearSegmentedColormap.from_list(
        "white_cmap", [(1, 1, 1), (1, 1, 1)], N=2)

    # This 'colour map' is the list of colours for the contour levels if the
    # contours are filled
    contour_cmap = [list(rgba_colour) for l in levels] + [list(rgba_colour)]
    contour_cmap[-1][-1] *= alpha
    for i, l in enumerate(levels):
        contour_cmap[i][-1] *= alpha * float(i) / (len(levels)+1)

    # Initialize smoothing
    if (isinstance(smooth, int_type) or isinstance(smooth, float_type)):
        smooth = [smooth, smooth]
    bins = []
    svalues = []
    for s in smooth:
        if isinstance(s, int_type):
            # If 's' is an integer, the weighted histogram has
            # 's' bins within the provided bounds
            bins.append(s)
            svalues.append(0.)
        else:
            # If 's' is a float, oversample the data relative to the
            # smoothing filter by a factor of 2, then use a Gaussian
            # filter to smooth the results
            bins.append(int(round(2. / s)))
            svalues.append(2.)

    # We'll make the 2D histogram to directly estimate the density
    try:
        H, X, Y = np.histogram2d(x.flatten(), y.flatten(), bins=bins,
                                 range=list(map(np.sort, span)),
                                 weights=weights)
    except ValueError:
        raise ValueError("It looks like at least one of your sample columns "
                         "have no dynamic range.")

    # Smooth the results
    if not np.all(svalues == 0.):
        H = norm_kde(H, svalues)

    # Compute the density levels
    Hflat = H.flatten()
    inds = np.argsort(Hflat)[::-1]
    Hflat = Hflat[inds]
    sm = np.cumsum(Hflat)
    sm /= sm[-1]
    V = np.empty(len(levels))
    for i, v0 in enumerate(levels):
        try:
            V[i] = Hflat[sm <= v0][-1]
        except:
            V[i] = Hflat[0]
    V.sort()
    m = (np.diff(V) == 0)
    if np.any(m) and plot_contours:
        logging.warning("Too few points to create valid contours.")
    while np.any(m):
        V[np.where(m)[0][0]] *= 1.0 - 1e-4
        m = (np.diff(V) == 0)
    V.sort()

    # Compute the bin centres
    X1, Y1 = 0.5 * (X[1:] + X[:-1]), 0.5 * (Y[1:] + Y[:-1])

    # Extend the array for the sake of the contours at the plot edges
    H2 = H.min() + np.zeros((H.shape[0] + 4, H.shape[1] + 4))
    H2[2:-2, 2:-2] = H
    H2[2:-2, 1] = H[:, 0]
    H2[2:-2, -2] = H[:, -1]
    H2[1, 2:-2] = H[0]
    H2[-2, 2:-2] = H[-1]
    H2[1, 1] = H[0, 0]
    H2[1, -2] = H[0, -1]
    H2[-2, 1] = H[-1, 0]
    H2[-2, -2] = H[-1, -1]
    X2 = np.concatenate([X1[0] + np.array([-2, -1]) * np.diff(X1[:2]), X1,
                         X1[-1] + np.array([1, 2]) * np.diff(X1[-2:])])
    Y2 = np.concatenate([Y1[0] + np.array([-2, -1]) * np.diff(Y1[:2]), Y1,
                         Y1[-1] + np.array([1, 2]) * np.diff(Y1[-2:])])

    # Plot the data points
    if plot_datapoints:
        if data_kwargs is None:
            data_kwargs = dict()
        data_kwargs["color"] = data_kwargs.get("color", colour)
        data_kwargs["ms"] = data_kwargs.get("ms", 2.0)
        data_kwargs["mec"] = data_kwargs.get("mec", "none")
        data_kwargs["alpha"] = data_kwargs.get("alpha", 0.1)
        ax.plot(x, y, "o", zorder=-1, rasterized=True, **data_kwargs)

    # Plot the base fill to hide the densest data points
    if (plot_contours or plot_density) and not no_fill_contours:
        ax.contourf(X2, Y2, H2.T, [V.min(), H.max()],
                    cmap=white_cmap, antialiased=False)

    if plot_contours and fill_contours:
        if contourf_kwargs is None:
            contourf_kwargs = dict()
        contourf_kwargs["colors"] = contourf_kwargs.get("colors", contour_cmap)
        contourf_kwargs["antialiased"] = contourf_kwargs.get("antialiased",
                                                             False)
        ax.contourf(X2, Y2, H2.T, np.concatenate([[0], V, [H.max()*(1+1e-4)]]),
                    **contourf_kwargs)

    # Plot the density map. This can't be plotted at the same time as the
    # contour fills
    elif plot_density:
        ax.pcolor(X, Y, H.max() - H.T, cmap=density_cmap)

    # Plot the contour edge colours
    if plot_contours:
        if contour_kwargs is None:
            contour_kwargs = dict()
        contour_kwargs["colors"] = contour_kwargs.get("colors", colour)
        ax.contour(X2, Y2, H2.T, V, **contour_kwargs)

    ax.set_xlim(span[0])
    ax.set_ylim(span[1])


def cornerplot(results, span=None, quantiles=[0.1587, 0.5, 0.8413],
               colour_plt='purple', colour_quantile='blue', smooth_hist=30, 
               smooth_corr=0.02, hist_kwargs=None, hist2d_kwargs=None, 
               labels=None, param_names=None, label_kwargs=None,
               show_titles=True, title_kwargs=None, title_fontsize = 12,
               truths=None, truth_colour='red', truth_kwargs=None, 
               max_n_ticks=5, top_ticks=False, use_math_text=False, 
               verbose=False, fig=None, model_idx = None, title_idx = None,
               two_sigma_upper_limits = [], two_sigma_lower_limits = [],
               title_vertical_padding = 0.1, dark_mode = False,
               alpha_hist = 0.4, alpha_hist_edge = 0.7):
    '''
    Generate a corner plot of the 1D and 2D marginalised posteriors.

    Args:
        results (dict):
            Results dictionary containing the samples and weights from a
            nested sampling retrieval.
        span (list of tuples or float):
            A list where each element is either a length-2 tuple containing
            lower and upper bounds or a float from `(0., 1.]` giving the
            fraction of (weighted) samples to include. If a fraction is provided,
            the bounds are chosen to be equal-tailed. If not specified, defaults
            to +/- 5σ range. Example: span = [(0., 10.), 0.95, (5., 6.)].
        quantiles (np.array of float):
            A list of fractional quantiles to overplot on the 1D marginalised
            posteriors as vertical dashed lines. Default is '[0.1587, 0.5, 0.8413]'
            (spanning the 68% / 1σ confidence interval).
        colour_plt (str):
            Matplotlib-style colour for the histograms and probability contours.
        colour_quantile (str):
            Matplotlib-style  for the vertical dashed quantile lines.
        smooth_hist (float or int):
            The standard deviation for the Gaussian kernel used to smooth the 1D
            histograms, expressed as a fraction of the span, if a float provided.
            If an integer is provided instead, this will instead default to a
            simple (weighted) histogram with 'bins=smooth'. Default is 30 bins.
        smooth_corr (float):
            The standard deviation for the Gaussian kernel used to smooth the 2D
            contours, expressed as a fraction of the span, if a float provided.
            Default is 2% smoothing.
        hist_kwargs (dict):
            Extra keyword arguments to send to the 1D histograms.
        hist2d_kwargs (dict):
            Extra keyword arguments to send to the 2D contours.
        labels (np.array of str):
            A list of names for each parameter. If not provided, the default
            name used when plotting will follow the math module 'x_i' style.
        param_names (np.array of str):
            List of parameter names used by POSEIDON for this retrieval.
        label_kwargs (dict):
            Extra keyword arguments that will be sent to the matplotlib axes
            'set_xlabel' and 'set_ylabel' methods.
        show_titles (bool):
            Whether to display a title above each 1D marginalised posterior
            showing the median along with the upper/lower bounds associated
            with the 1σ confidence interval. Default is True.
        title_kwargs (dict):
            Extra keyword arguments that will be sent to the matplotlib axes
            'set_title' command.
        truths (list of float):
            A list of reference values that will be overplotted on the traces
            and marginalised 1D histograms as solid horizontal/vertical lines.
            Individual values can be exempt using 'None'. Default is 'None'.
        truth_colour (str or list of str):
            Matplotlib-style colour (either a single colour or a different
            value for each subplot) used when plotting 'truths'. Default is 'red'.
        truth_kwargs (dict):
            Extra keyword arguments that will be used for plotting the vertical
            and horizontal lines with 'truths'.
        max_n_ticks (int):
            Maximum number of ticks allowed. Default is '5'.
        top_ticks (bool):
            Whether to label the top (rather than bottom) ticks. Default is False.
        use_math_text (bool):
            Whether the axis tick labels for very large/small exponents should be
            displayed as powers of 10 rather than using 'e'. Default is False.
        verbose (bool):
            Whether to print the values of the computed quantiles associated with
            each parameter. Default is False.
        fig (matplotlib figure object):
            If provided, overplot the traces and marginalised 1D histograms
            onto the provided figure. Otherwise, by default an internal figure
            is generated.
        model_idx (int):
            Index of this model when overplotting multiple retrievals.
        title_idx (list of int):
            Vertical stacking position of the title and limit arrow for each
            parameter when overplotting (defaults to model_idx for all
            parameters). Used so titles stay adjacent when some models do
            not contain a given parameter.
        two_sigma_upper_limits (list of str):
            List of parameters for which the 2σ upper limit will be plotted instead of the 1σ range.
        two_sigma_lower_limits (list of str):
            List of parameters for which the 2σ lower limit will be plotted instead of the 1σ range.
        title_vertical_padding (float):
            Vertical padding for the titles for multiple overlapping corner plots.
        dark_mode (bool):
            If True, uses a dark background with white text and axes.
            Defaults to False (light mode).
        alpha_hist (float):
            Transparency for the 1D histograms and 2D correlations. Defaults
            to 0.4.
        alpha_hist_edge (float):
            Transparency for the 1D histogram borders. Defaults to 0.7.
    
    Returns:
        cornerplot (matplotlib figure, matplotlib axes objects):
            Output corner plot.

    '''

    # Select theme for dark/light mode
    theme = dark_theme if dark_mode else light_theme

    # Initialise values
    if quantiles is None:
        quantiles = []
    if truth_kwargs is None:
        truth_kwargs = dict()
    if label_kwargs is None:
        label_kwargs = dict()
    if title_kwargs is None:
        title_kwargs = dict()
    if hist_kwargs is None:
        hist_kwargs = dict()
    if hist2d_kwargs is None:
        hist2d_kwargs = dict()

    # Set defaults
    hist_kwargs['alpha'] = hist_kwargs.get('alpha', alpha_hist)
    hist2d_kwargs['alpha'] = hist2d_kwargs.get('alpha', 0.8)
    truth_kwargs['linestyle'] = truth_kwargs.get('linestyle', 'solid')
    truth_kwargs['linewidth'] = truth_kwargs.get('linewidth', 2)
    truth_kwargs['alpha'] = truth_kwargs.get('alpha', 0.7)
    
    title_fmt_default = '.2f'

    # Extract weighted samples
    samples = results['samples']
    try:
        weights = np.exp(results['logwt'] - results['logz'][-1])
    except:
        weights = results['weights']

    # Deal with 1D results. A number of extra catches are also here in case 
    # users are trying to plot other results besides the `Results` instance
    samples = np.atleast_1d(samples)
    if len(samples.shape) == 1:
        samples = np.atleast_2d(samples)
    else:
        assert len(samples.shape) == 2, "Samples must be 1- or 2-D."
        samples = samples.T
    assert samples.shape[0] <= samples.shape[1], "There are more " \
                                                 "dimensions than samples!"
    ndim, nsamps = samples.shape

    # Flag parameters absent from this model (all samples are NaN)
    param_present = ~np.all(np.isnan(samples), axis = 1)

    # By default, stack titles for each parameter in order of model index
    if ((title_idx is None) and (model_idx is not None)):
        title_idx = [model_idx for i in range(ndim)]

    # Check weights
    if weights.ndim != 1:
        raise ValueError("Weights must be 1-D.")
    if nsamps != weights.shape[0]:
        raise ValueError("The number of weights and samples disagree!")

    # Determine plotting bounds
    if span is None:
        span = [0.999999426697 for i in range(ndim)]
    span = list(span)
    if len(span) != ndim:
        raise ValueError("Dimension mismatch between samples and span.")
    for i, _ in enumerate(span):
        try:
            xmin, xmax = span[i]
        except:
            q = [0.5 - 0.5 * span[i], 0.5 + 0.5 * span[i]]
            span[i] = _quantile(samples[i], q, weights=weights)

    # Set labels
    if labels is None:
        labels = [r"$x_{"+str(i+1)+"}$" for i in range(ndim)]

    # Setting up smoothing
    if (isinstance(smooth_hist, int_type) or isinstance(smooth_hist, float_type)):
        smooth_hist = [smooth_hist for i in range(ndim)]
    if (isinstance(smooth_corr, int_type) or isinstance(smooth_corr, float_type)):
        smooth_corr = [smooth_corr for i in range(ndim)]

    # Setup axis layout (from `corner.py`)
    factor = 2.0  # size of side of one panel
    lbdim = 0.5 * factor  # size of left/bottom margin
    trdim = 0.2 * factor  # size of top/right margin
    whspace = 0.05  # size of width/height margin
    plotdim = factor * ndim + factor * (ndim - 1.) * whspace  # plot size
    dim = lbdim + plotdim + trdim  # total size
        
    # Initialize figure.
    if (fig is None and model_idx is None) or (fig is None and model_idx == 0):
        fig, axes = plt.subplots(ndim, ndim, figsize=(dim, dim))
        fig.patch.set_facecolor(theme['fig_colour'])
    elif fig is not None and model_idx is not None:
        try:
            fig, axes = fig
            axes = np.array(axes).reshape((ndim, ndim))
            # show_titles = False
        except:
            raise ValueError("Mismatch between axes and dimension.")
    else:
        raise ValueError(
            "Must provide both existing figure and overplot index when overplotting."
        )

    # Format figure
    lb = lbdim / dim
    tr = (lbdim + plotdim) / dim
    fig.subplots_adjust(left=lb, bottom=lb, right=tr, top=tr,
                        wspace=whspace, hspace=whspace)

    # Determine the maximum value of all histograms for each parameter
    for i, x in enumerate(samples):

        # Skip parameters absent from this model
        if (param_present[i] == False):
            continue

        param_name = param_names[i]
        sx_hist = smooth_hist[i]
        if isinstance(sx_hist, int_type):
            n, b = np.histogram(x, bins=sx_hist, weights=weights,
                                range=np.sort(span[i]), density=True)
        else:
            bins = int(round(10. / sx_hist))
            n, b = np.histogram(x, bins=bins, weights=weights,
                                range=np.sort(span[i]), density=True)
            n = norm_kde(n, 10.)
        
        # Update the global maximum histogram value for this parameter
        if model_idx is not None:
            if param_name not in global_max_hist_values:
                global_max_hist_values[param_name] = max(n)
            else:
                global_max_hist_values[param_name] = max(global_max_hist_values[param_name], max(n))

    # Determine the maximum value of all histograms for each parameter
    max_hist_values = np.zeros(ndim)
    for i, x in enumerate(samples):

        # Skip parameters absent from this model
        if (param_present[i] == False):
            continue

        sx_hist = smooth_hist[i]
        if isinstance(sx_hist, int_type):
            n, b = np.histogram(x, bins=sx_hist, weights=weights,
                                range=np.sort(span[i]), density=True)
        else:
            bins = int(round(10. / sx_hist))
            n, b = np.histogram(x, bins=bins, weights=weights,
                                range=np.sort(span[i]), density=True)
            n = norm_kde(n, 10.)
        max_hist_values[i] = max(max_hist_values[i], max(n))

    # Plotting
    for i, x in enumerate(samples):

        # Skip parameters absent from this model
        if (param_present[i] == False):
            continue
        
        param_name = param_names[i]
        
        if np.shape(samples)[0] == 1:
            ax = axes
        else:
            ax = axes[i, i]

        # Plot the 1-D marginalized posteriors.

        # Setup axes
        ax.set_facecolor(theme['fig_colour'])
        for spine in ax.spines.values():
            spine.set_edgecolor(theme['ax_edge_colour'])
        ax.tick_params(colors=theme['tick_colour'], which='both')
        ax.set_xlim(span[i])
        if max_n_ticks == 0:
            ax.xaxis.set_major_locator(NullLocator())
            ax.yaxis.set_major_locator(NullLocator())
        else:
            ax.xaxis.set_major_locator(MaxNLocator(max_n_ticks,
                                                   prune="lower"))
            ax.yaxis.set_major_locator(NullLocator())
        
        # Label axes
        sf = ScalarFormatter(useMathText=use_math_text)
        ax.xaxis.set_major_formatter(sf)
        if i < ndim - 1:
            if top_ticks:
                ax.xaxis.set_ticks_position("top")
                [l.set_rotation(45) for l in ax.get_xticklabels()]
            else:
                ax.set_xticklabels([])
        else:
            [l.set_rotation(45) for l in ax.get_xticklabels()]
            ax.set_xlabel(labels[i], color=theme['text_colour'], **label_kwargs)
            ax.xaxis.set_label_coords(0.5, -0.3)
        
        # Generate distribution
        sx_hist = smooth_hist[i]
        if isinstance(sx_hist, int_type):
            # If `sx` is an integer, plot a weighted histogram with
            # `sx` bins within the provided bounds.
            # The histogram is normalised to unit area (density = True), so
            # posteriors from multiple retrievals can be compared honestly.
            n, b, patches = ax.hist(x, bins=sx_hist, weights=weights, color=colour_plt,
                              edgecolor=theme['ax_edge_colour'], lw = 0.8,
                              range=np.sort(span[i]), density=True,
                              **hist_kwargs)
            # Add border
         #   n, b, _ = ax.hist(x, bins=sx_hist, weights=weights, edgecolor='black',
         #                     range=np.sort(span[i]), facecolor='None', lw = 0.8, 
         #                     alpha = 1.0,
         #                     **hist_kwargs)
        else:
            # If `sx` is a float, oversample the data relative to the
            # smoothing filter by a factor of 10, then use a Gaussian
            # filter to smooth the results.
            # The histogram is normalised to unit area before smoothing.
            bins = int(round(10. / sx_hist))
            n, b = np.histogram(x, bins=bins, weights=weights,
                                range=np.sort(span[i]), density=True)
            n = norm_kde(n, 10.)
            b0 = 0.5 * (b[1:] + b[:-1])
            n, b, patches = ax.hist(b0, bins=b, weights=n,
                              range=np.sort(span[i]), color=colour_plt,
                              edgecolor=theme['ax_edge_colour'],
                              **hist_kwargs)
            # Add border
          #  n, b, _ = ax.hist(b0, bins=b, weights=n,
          #                    range=np.sort(span[i]), color='black',
          #                    facecolor='None', lw = 0.8,
          #                    **hist_kwargs)

        for patch in patches:
            face_colour = patch.get_facecolor()
            edge_colour = patch.get_edgecolor()
            if edge_colour[3] == 0.0:
                edge_colour = matplotlib.colors.to_rgba(theme['ax_edge_colour'])
            patch.set_alpha(None)
            patch.set_facecolor((*face_colour[:3], hist_kwargs['alpha']))
            patch.set_edgecolor((*edge_colour[:3], alpha_hist_edge))
            
        # Set the y-axis limit based on the global maximum value
        if model_idx is not None:
            ax.set_ylim([0., global_max_hist_values[param_name] * 1.05])
        else:
            ax.set_ylim([0., max_hist_values[i] * 1.05])

        # Plot quantiles
        if quantiles is not None and len(quantiles) > 0:
            qs = _quantile(x, quantiles, weights=weights)

            colour_quantile_plt = scale_lightness(colour_quantile, 0.85)  # Make darker than histogram

            # Plot median and one sigma limits by default
            if ((len(two_sigma_upper_limits) == 0) and (len(two_sigma_lower_limits) == 0)):
                for i_q, q in enumerate(qs):
                    if (quantiles[i_q] == 0.5):   # For median
                        ax.axvline(q, lw=2, ls="-", alpha=0.7, color=colour_quantile_plt)
                    else:
                        ax.axvline(q, lw=1, ls="dashed", color=colour_quantile_plt)
                if verbose:
                    print("Quantiles:")
                    print(labels[i], [blob for blob in zip(quantiles, qs)])
            else:
                if (param_name in two_sigma_upper_limits):
                    qh = _quantile(x, [0.95], weights=weights)[0]
                    
                    # Plot arrow for upper limit
                    if model_idx is not None:
                        arrow_y_pos = 0.9 - 0.05 * title_idx[i]
                    else:
                        arrow_y_pos = 0.9
                    ax.axvline(qh, lw=2, ls="-", color=colour_quantile_plt)
                    ax.annotate('', xy=(qh, arrow_y_pos), 
                                xytext=((qh - (0.2 * (ax.get_xlim()[1] - ax.get_xlim()[0]))), arrow_y_pos), 
                                xycoords=('data', 'axes fraction'), textcoords=('data', 'axes fraction'),
                                arrowprops=dict(facecolor=colour_quantile_plt, color = colour_quantile_plt, 
                                                edgecolor=colour_quantile_plt, arrowstyle='<|-', lw=2, ls='-',
                                                shrinkA=0, shrinkB=0))
                    if verbose:
                        print("Quantiles:")
                        print(labels[i] + ": 2 sigma upper = " + str(qh))
                elif (param_name in two_sigma_lower_limits):
                    ql = _quantile(x, [0.05], weights=weights)[0]

                    # Plot arrow for lower limit
                    if model_idx is not None:
                        arrow_y_pos = 0.9 - 0.05 * title_idx[i]
                    else:
                        arrow_y_pos = 0.9
                    ax.axvline(ql, lw=2, ls="-", color=colour_quantile_plt)
                    ax.annotate('', xy=(ql + (0.2 * (ax.get_xlim()[1] - ax.get_xlim()[0])), arrow_y_pos), 
                                xytext=(ql, arrow_y_pos), 
                                xycoords=('data', 'axes fraction'), textcoords=('data', 'axes fraction'),
                                arrowprops=dict(facecolor=colour_quantile_plt, color = colour_quantile_plt, 
                                                edgecolor=colour_quantile_plt, arrowstyle='-|>', lw=2, ls='-',
                                                shrinkA=0, shrinkB=0))
                    if verbose:
                        print("Quantiles:")
                        print(labels[i] + ": 2 sigma lower = " + str(ql))
                else:
                    for i_q, q in enumerate(qs):
                        if (quantiles[i_q] == 0.5):   # For median
                            ax.axvline(q, lw=2, ls="-", alpha=0.7, color=colour_quantile_plt)
                        else:
                            ax.axvline(q, lw=1, ls="dashed", color=colour_quantile_plt)
                    if verbose:
                        print("Quantiles:")
                        print(labels[i], [blob for blob in zip(quantiles, qs)])
        
        # Add truth value(s)
        if truths is not None and truths[i] is not None:
            try:
                [ax.axvline(t, color=truth_colour, **truth_kwargs)
                 for t in truths[i]]
            except:
                ax.axvline(truths[i], color=truth_colour, **truth_kwargs)
        
        # Set titles
        if show_titles:
            title = None

            # Plot one sigma limits by default
            if ((len(two_sigma_upper_limits) == 0) and (len(two_sigma_lower_limits) == 0)):
                ql, qm, qh = _quantile(x, quantiles, weights=weights)
                q_minus, q_plus = qm - ql, qh - qm

            # Plot 2 sigma upper/lower limits where user flags the given parameter
            else:
                if (param_name in two_sigma_upper_limits):
                    qh = _quantile(x, [0.95], weights=weights)[0]
                elif (param_name in two_sigma_lower_limits):
                    ql = _quantile(x, [0.05], weights=weights)[0]
                else:
                    ql, qm, qh = _quantile(x, quantiles, weights=weights)
                    q_minus, q_plus = qm - ql, qh - qm

            if (("T" in param_name) or ("T_" in param_name)) and ("log" not in param_name):
                title_fmt = ".0f"
            elif (param_name == "a") or (param_name == "b"):  # for high res scaling parameters
                title_fmt = ".2f"
            elif "delta_rel" in param_name:
                title_fmt = ".0f"
            elif "R_p_ref" in param_name:

                # Set precision from the 1σ interval (ql / qh may hold 2σ limits)
                sigma_R_p_ref = 0.5 * np.diff(_quantile(x, [0.16, 0.84], weights=weights))[0]
                label_exponent = round_sig_figs(np.floor(np.log10(np.abs(sigma_R_p_ref))), 1)
                if label_exponent == -2.0:
                    title_fmt = ".2f"
                elif label_exponent == -3.0:
                    title_fmt = ".3f"
                elif label_exponent == -4.0:
                    title_fmt = ".4f"
                else:
                    title_fmt = ".2f"
            elif "d" in param_name:
                title_fmt = ".3f"
            else:
                title_fmt = title_fmt_default

            fmt = "{{0:{0}}}".format(title_fmt).format

            # Title has +/- 1 sigma limits by default
            if ((len(two_sigma_upper_limits) == 0) and (len(two_sigma_lower_limits) == 0)):
                title = r"${{{0}}}_{{-{1}}}^{{+{2}}}$"
                title = title.format(fmt(qm), fmt(q_minus), fmt(q_plus))
                title = "{0} = {1}".format(labels[i], title)

            # Title has 2 sigma upper/lower limits where user flags the given parameter
            else:
                if (param_name in two_sigma_upper_limits):
                    title = r"${{{0}}}$"
                    title = title.format(fmt(qh))
                    title = "{0} < {1}".format(labels[i], title)
                elif (param_name in two_sigma_lower_limits):
                    title = r"${{{0}}}$"
                    title = title.format(fmt(ql))
                    title = "{0} > {1}".format(labels[i], title)
                else:
                    title = r"${{{0}}}_{{-{1}}}^{{+{2}}}$"
                    title = title.format(fmt(qm), fmt(q_minus), fmt(q_plus))
                    title = "{0} = {1}".format(labels[i], title)

            if model_idx is not None:
                ax.text(0.5, 1 + title_idx[i] * title_vertical_padding,
                        title,
                        horizontalalignment="center",
                        verticalalignment="bottom",
                        color=colour_plt,
                        transform=ax.transAxes,
                        fontsize=title_fontsize,
                        **title_kwargs,
                       )
            else:
                ax.set_title(title, fontsize=title_fontsize,
                             color=theme['text_colour'], **title_kwargs)
        else:
            ax.set_title(None)

        for j, y in enumerate(samples):
            if np.shape(samples)[0] == 1:
                ax = axes
            else:
                ax = axes[i, j]

            # Plot the 2-D marginalized posteriors.

            # Setup axes.
            if j > i:
                ax.set_frame_on(False)
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            elif j == i:
                continue

            ax.set_facecolor(theme['fig_colour'])
            for spine in ax.spines.values():
                spine.set_edgecolor(theme['ax_edge_colour'])
            ax.tick_params(colors=theme['tick_colour'], which='both')

            if max_n_ticks == 0:
                ax.xaxis.set_major_locator(NullLocator())
                ax.yaxis.set_major_locator(NullLocator())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(max_n_ticks,
                                                       prune="lower"))
                ax.yaxis.set_major_locator(MaxNLocator(max_n_ticks,
                                                       prune="lower"))
            # Label axes.
            sf = ScalarFormatter(useMathText=use_math_text, useOffset=False)
            ax.xaxis.set_major_formatter(sf)
            ax.yaxis.set_major_formatter(sf)
            if i < ndim - 1:
                ax.set_xticklabels([])
            else:
                [l.set_rotation(45) for l in ax.get_xticklabels()]
                ax.set_xlabel(labels[j], color=theme['text_colour'], **label_kwargs)
                ax.xaxis.set_label_coords(0.5, -0.3)
            if j > 0:
                ax.set_yticklabels([])
            else:
                [l.set_rotation(45) for l in ax.get_yticklabels()]
                ax.set_ylabel(labels[i], color=theme['text_colour'], **label_kwargs)
                ax.yaxis.set_label_coords(-0.3, 0.5)

            # Skip correlations with a parameter absent from this model
            if (param_present[j] == False):
                continue

            # Generate distribution.
            sx_corr = smooth_corr[j]
            sy_corr = smooth_corr[j]
            check_ix = isinstance(sx_corr, int_type)
            check_iy = isinstance(sy_corr, int_type)
            if check_ix and check_iy:
                fill_contours = False
                plot_contours = False
            else:
                fill_contours = True
                plot_contours = True
            hist2d_kwargs['fill_contours'] = hist2d_kwargs.get('fill_contours',
                                                               fill_contours)
            hist2d_kwargs['plot_contours'] = hist2d_kwargs.get('plot_contours',
                                                               plot_contours)
            _hist2d(y, x, ax=ax, span=[span[j], span[i]],
                    weights=weights, colour=colour_plt, smooth=[sy_corr, sx_corr],
                    **hist2d_kwargs)
            
            # Add truth values
            if truths is not None:
                if truths[j] is not None:
                    try:
                        [ax.axvline(t, color=truth_colour, **truth_kwargs)
                         for t in truths[j]]
                    except:
                        ax.axvline(truths[j], color=truth_colour,
                                   **truth_kwargs)
                if truths[i] is not None:
                    try:
                        [ax.axhline(t, color=truth_colour, **truth_kwargs)
                         for t in truths[i]]
                    except:
                        ax.axhline(truths[i], color=truth_colour,
                                   **truth_kwargs)

    return (fig, axes)


def generate_cornerplot(planet, model, params_to_plot = None, 
                        retrieval_name = None, true_vals = None,
                        colour_scheme = '#984ea3', span = None, corner_name = None,
                        two_sigma_upper_limits = [], two_sigma_lower_limits = [],
                        N_bins = 30, dark_mode = False, labels = None, colour_quantile = 'royalblue',
                        label_kwargs = {'fontsize':18},
                        alpha_hist = 0.5, alpha_hist_edge = 0.7,
                        save_fig = True,
                        ):
    '''
    Generate giant triangle plot of doom to visualise the results of a 
    POSEIDON retrieval.

    Args:
        planet (dict):
            Collection of planetary properties used by POSEIDON.
        model (dict):
            Dictionary containing the description of the POSEIDON model.
        retrieval_name (str):
            Optional retrieval name suffix after the model name.
        true_vals (list of float):
            True values of parameters to overplot.
        colour_scheme (str with hex code):
            Desired colour for the histograms and probability contours.
        span (list of tuples of float):
            Range to plot for each parameter (overrules default +/- 5σ range).
        corner_name (str):
            Optional file name prefix for the corner plot.
        two_sigma_upper_limits (list of str):
            List of parameters for which the 2σ upper limit will be plotted instead of the 1σ range.
        two_sigma_lower_limits (list of str):
            List of parameters for which the 2σ lower limit will be plotted instead of the 1σ range.
        N_bins (int):
            Number of bins to use for the histograms.
        dark_mode (bool, optional):
            If True, uses a dark background with white text and axes.
            Defaults to False (light mode).
        labels (list of str, optional):
            Custom labels for the parameters to use on the plot axes.
            If not provided, default LaTeX-style labels will be generated.
        colour_quantile (str, optional):
            Colour for the quantile lines on the 1D histograms. Default is 'royalblue'.
        label_kwargs (dict, optional):
            Extra keyword arguments that will be sent to the matplotlib axes
            'set_xlabel' and 'set_ylabel' methods.
        alpha_hist (float or list of floats, optional):
            Transparency for the 1D histograms and 2D correlations. A list may contain the
            transparency for this model as its only element. Defaults to 0.5.
        alpha_hist_edge (float, optional):
            Transparency for the 1D histogram borders. Defaults to 0.7.
        save_fig (bool, optional):
            If True, saves a PDF in the POSEIDON output folder.
    
    Returns:
        fig (matplotlib figure object):
            Your new triangle plot of doom. Use responsibly!

    '''


    # Only generate a cornerplot using the first core
    if (rank == 0):

        # Confirm valid inputs
        if (len(two_sigma_lower_limits) != 0) and (len(two_sigma_lower_limits) != 0):
            for param in two_sigma_upper_limits:
                if (param in two_sigma_lower_limits):
                    raise Exception("Cannot have both a two sigma lower and upper limit for a given parameter.")
    
        # Unpack planet name
        planet_name = planet['planet_name']

        # Unpack model properties
        model_name = model['model_name']
        param_names = model['param_names']
        n_params = len(param_names)

        if (retrieval_name is None):
            retrieval_name = model_name
        else:
            retrieval_name = model_name + '_' + retrieval_name

        # Identify output directory location
        output_dir = './POSEIDON_output/' + planet_name + '/retrievals/'

        # Load relevant output directory
        
        output_prefix = (output_dir + 'MultiNest_raw/' + retrieval_name + '-')

        # Run PyMultiNest analyser to extract posterior samples and model evidence
        a = pymultinest.Analyzer(n_params, outputfiles_basename = output_prefix,
                                 verbose = False)
        s = a.get_stats()
        
        print('Generating corner plot ...')

        # Extract quantities needed to use the Dynesty corner plotting script
        data = a.get_data()
        i = data[:, 1].argsort()[::-1]
        if params_to_plot is not None:
            indices_to_plot = [
                list(param_names).index(param) for param in params_to_plot
            ]
            samples = data[i][:, [2 + index for index in indices_to_plot]]
        else:
            params_to_plot = param_names
            samples = data[i, 2:]
        weights = data[i, 0]
        loglike = data[i, 1]
        Z = s["global evidence"]
        logvol = np.log(weights) + 0.5 * loglike + Z
        logvol = logvol - logvol.max()
        
        # Package results dictionary expected by the cornerplot function
        results = dict(samples=samples, weights=weights, logvol=logvol)
        
        # Calculate 2D levels for 1, 2, 3 sigma contours    
        levels = 1.0 - np.exp(-0.5 * np.array([1.0, 2.0, 3.0]) ** 2)

        # If custom labels are not provided, generate default LaTeX names for each parameter for plot axes
        if not labels:
            # Generate LaTeX names for each parameter for plot axes
            labels = generate_latex_param_names(params_to_plot)
        
        if isinstance(alpha_hist, list):
            if len(alpha_hist) != 1:
                raise Exception("For a single model, alpha_hist must be a scalar or a list with one value.")
            alpha_hist_model = alpha_hist[0]
        else:
            alpha_hist_model = alpha_hist

        # Generate corner plot
        fig, axes = cornerplot(results, 
                               quantiles=[0.1587, 0.5, 0.8413],  
                               smooth_hist=N_bins, 
                               smooth_corr=0.02, 
                               colour_plt=colour_scheme,
                               colour_quantile=colour_quantile,
                               show_titles=True,\
                               labels=labels, 
                               param_names=params_to_plot,
                               truths=true_vals, 
                               span=span,
                               truth_colour='green',
                               label_kwargs=label_kwargs, 
                               hist_kwargs={'histtype':'stepfilled'},
                               hist2d_kwargs={'plot_contours': True,
                                              'fill_contours': True,
                                              'levels': levels,
                                              'plot_datapoints': False},
                               two_sigma_upper_limits=two_sigma_upper_limits,
                               two_sigma_lower_limits=two_sigma_lower_limits,
                               dark_mode=dark_mode,
                               alpha_hist=alpha_hist_model,
                               alpha_hist_edge=alpha_hist_edge,
                              )

        # Set plot file name
        if (corner_name is None):
            results_prefix = output_dir + 'results/' + retrieval_name
        else:
            results_prefix = output_dir + 'results/' + corner_name

        # Save corner plot in results directories
        if (save_fig == True):
            fig.savefig(results_prefix + '_corner.pdf', bbox_inches = 'tight',
                        facecolor = fig.get_facecolor())

        return fig


def generate_overplot(planet, models, params_to_plot = None, 
                      model_display_names = None, true_vals = None,
                      truth_colour = 'green', colour_schemes = ['royalblue', 'orangered'], 
                      span = None, overplot_name = None, 
                      annotation_text_size = 20, title_font_size = 12,
                      two_sigma_upper_limits = [], two_sigma_lower_limits = [],
                      external_samples = [], external_param_names = [],
                      title_vertical_padding = 0.1, N_bins = 30,
                      dark_mode = False,
                      alpha_hist = 0.4,
                      alpha_hist_edge = 0.7,
                      save_fig = True,
                      ):
    '''
    Generate overplotted giant triangle plot of doom to visualise the results 
    of multiple POSEIDON retrievals.

    Args:
        planet (dict):
            Collection of planetary properties used by POSEIDON.
        model (dict):
            Dictionary containing the description of the POSEIDON model.
        retrieval_name (str):
            Optional retrieval name suffix after the model name.
        true_vals (list of float):
            True values of parameters to overplot.
        colour_scheme (str with hex code):
            Desired colour for the histograms and probability contours.
        span (list of tuples of float):
            Range to plot for each parameter (overrules default +/- 5σ range).
            The same range is used for every model, with the default range
            being the union of each model's +/- 5σ range.
        overplot_name (str):
            Optional file name prefix for the overplot.
        two_sigma_upper_limits (list of str):
            List of parameters for which the 2σ upper limit will be plotted instead of the 1σ range.
        two_sigma_lower_limits (list of str):
            List of parameters for which the 2σ lower limit will be plotted instead of the 1σ range.
        external_samples (list of np.array):
            List of external samples to overplot. Each element should be a 2D
            array of shape (N_samples, N_params).
        external_param_names (list of np.array):
            List of parameter names for each external sample. Each element
            should be a 1D array of shape (N_params,).
        title_vertical_padding (float):
            Vertical padding for the titles for multiple overlapping corner plots.
        N_bins (int):
            Number of bins to use for the histograms.
        dark_mode (bool, optional):
            If True, uses a dark background with white text and axes.
            Defaults to False (light mode).
        alpha_hist (float or list of floats, optional):
            Transparency for the 1D histograms and 2D correlations. A list sets a separate value
            for each retrieval model. Defaults to 0.4.
        alpha_hist_edge (float, optional):
            Transparency for the 1D histogram borders. Defaults to 0.7.
        save_fig (bool, optional):
            If True, saves a PDF in the POSEIDON output folder.

    Returns:
        fig (matplotlib figure object):
            Your new triangle plot of doom. Use responsibly!

    '''

    # Only generate a cornerplot using the first core
    if rank == 0:

        N_models = len(models)

        # Check for correct settings
        if ((len(colour_schemes) != N_models)):
            raise Exception("Number of colours does not match number of models.")
        if (len(two_sigma_lower_limits) != 0) and (len(two_sigma_lower_limits) != 0):
            for param in two_sigma_upper_limits:
                if (param in two_sigma_lower_limits):
                    raise Exception("Cannot have both a two sigma lower and upper limit for a given parameter.")

        # Unpack planet name
        planet_name = planet["planet_name"]

        existing_fig = None

        if model_display_names is None:
            model_display_names = [model["model_name"] for model in models]

        # Calculate 2D levels for 1, 2, 3 sigma contours
        levels = 1.0 - np.exp(-0.5 * np.array([1.0, 2.0, 3.0]) ** 2)

        # Generate LaTeX names for each parameter for plot axes
        if (params_to_plot is not None):
            params_latex = generate_latex_param_names(params_to_plot)
        else:
            params_latex = generate_latex_param_names(models[0]['param_names'])

        # Identify output directory location
        output_dir = "./POSEIDON_output/" + planet_name + "/retrievals/"

        # Clear histogram maxima stored by any previous overplot
        global_max_hist_values.clear()

        # Initialise lists to store the samples and settings for each model
        results_list = []
        alpha_hist_list = []
        upper_limits_list = []
        lower_limits_list = []

        # Loop over each retrieval model to load its posterior samples
        for m in range(N_models):

            model = models[m]

            if isinstance(alpha_hist, list):
                if len(alpha_hist) != N_models:
                    raise Exception("Number of alpha_hist values does not match number of models.")
                alpha_hist_model = alpha_hist[m]
            else:
                alpha_hist_model = alpha_hist

            # Determine if each model has its own separate upper or lower limits
            is_list_of_lists_upper = all(isinstance(item, list) for item in two_sigma_upper_limits)
            is_list_of_lists_lower = all(isinstance(item, list) for item in two_sigma_lower_limits)

            if (is_list_of_lists_upper == True) and (len(two_sigma_upper_limits) != 0):
                two_sigma_upper_limits_m = two_sigma_upper_limits[m]
            else:
                two_sigma_upper_limits_m = two_sigma_upper_limits

            if (is_list_of_lists_lower == True) and (len(two_sigma_lower_limits) != 0):
                two_sigma_lower_limits_m = two_sigma_lower_limits[m]
            else:
                two_sigma_lower_limits_m = two_sigma_lower_limits

            # For POSEIDON retrieval samples
            if (len(external_samples) == 0):

                # Unpack model properties
                model_name = model["model_name"]
                param_names = model["param_names"]
                n_params = len(param_names)

                # Load relevant output directory

                output_prefix = output_dir + "MultiNest_raw/" + model_name + "-"

                # Run PyMultiNest analyser to extract posterior samples and model evidence
                a = pymultinest.Analyzer(
                    n_params, outputfiles_basename=output_prefix, verbose=False
                )
                s = a.get_stats()

                print(f"Generating corner plot {m+1}...")

                # Extract quantities needed to use the Dynesty corner plotting script
                data = a.get_data()
                i = data[:, 1].argsort()[::-1]
                if (params_to_plot is None):
                    params_to_plot = list(param_names)

                # Parameters absent from this model are filled with NaN, so
                # their panels are skipped for this model
                samples = np.full((len(i), len(params_to_plot)), np.nan)

                for q, param in enumerate(params_to_plot):
                    if (param in param_names):
                        samples[:,q] = data[i, 2 + list(param_names).index(param)]

                weights = data[i, 0]
                loglike = data[i, 1]
                Z = s["global evidence"]
                logvol = np.log(weights) + 0.5 * loglike + Z
                logvol = logvol - logvol.max()

                # Package results dictionary expected by the cornerplot function
                results = dict(samples=samples, weights=weights, logvol=logvol)

            # When using external samples
            else:
                param_names = np.array(external_param_names[m])

                samples = external_samples[m]

                N_samples = len(samples[:,0])

                # Extract samples only for parameters in params_to_plot, with
                # parameters absent from this model filled with NaN
                samples_plot = np.full((N_samples, len(params_to_plot)), np.nan)

                for q, param in enumerate(params_to_plot):
                    if (param in param_names):
                        samples_plot[:,q] = samples[:, list(param_names).index(param)]

                samples = samples_plot

                weights = np.ones(N_samples) / N_samples   # Assume equally weighted!

                # Package results dictionary expected by the cornerplot function
                results = dict(samples=samples, weights=weights, logvol=None)

            # Store this model's samples and plot settings
            results_list.append(results)
            alpha_hist_list.append(alpha_hist_model)
            upper_limits_list.append(two_sigma_upper_limits_m)
            lower_limits_list.append(two_sigma_lower_limits_m)

        #***** Compute a common plotting range shared by all models *****#

        # Using the same span for each model ensures identical histogram bins
        # and axis limits, so no model's posterior is clipped
        N_params_plot = results_list[0]['samples'].shape[1]

        # Default span is the 99.9999% (~5σ) credible range of each parameter
        if (span is None):
            span_in = [0.999999426697 for i in range(N_params_plot)]
        else:
            span_in = list(span)

        if (len(span_in) != N_params_plot):
            raise Exception("Error: the length of span does not match the " +
                            "number of parameters being plotted.")

        shared_span = []

        for i in range(N_params_plot):

            # An explicit (min, max) range is used as provided
            try:
                x_min, x_max = span_in[i]
                shared_span.append((x_min, x_max))

            # Otherwise, take the union of each model's credible range
            except TypeError:
                q = [0.5 - 0.5 * span_in[i], 0.5 + 0.5 * span_in[i]]
                x_min_models = []
                x_max_models = []

                for results in results_list:

                    x = results['samples'][:,i]

                    # Skip models that do not contain this parameter
                    if np.all(np.isnan(x)):
                        continue

                    x_min_m, x_max_m = _quantile(x, q, weights = results['weights'])
                    x_min_models.append(x_min_m)
                    x_max_models.append(x_max_m)

                if (len(x_min_models) == 0):
                    raise Exception("Error: " + params_to_plot[i] + " is not a " +
                                    "free parameter in any of the models.")

                shared_span.append((np.min(x_min_models), np.max(x_max_models)))

        # Flag which parameters each model contains
        param_present = np.array([~np.all(np.isnan(results['samples']), axis = 0)
                                  for results in results_list])

        # Loop over each retrieval model to add it to the overplot
        for m in range(N_models):

            results = results_list[m]

            # Stack each title above those of earlier models containing the
            # same parameter, so titles stay adjacent regardless of model order
            title_idx = np.sum(param_present[:m,:], axis = 0)

            # Generate corner plot
            existing_fig = cornerplot(results,
                                      quantiles=[0.1587, 0.5, 0.8413],
                                      smooth_hist=N_bins,
                                      smooth_corr=0.02,
                                      colour_plt=colour_schemes[m],
                                      colour_quantile=colour_schemes[m],
                                      show_titles=True,
                                      title_fontsize=title_font_size,
                                      labels=params_latex,
                                      param_names=params_to_plot,
                                      truths=true_vals,
                                      span=shared_span,
                                      truth_colour=truth_colour,
                                      label_kwargs={'fontsize': 18},
                                      hist_kwargs={'histtype': 'stepfilled'},
                                      hist2d_kwargs={'plot_contours': True,
                                                    'fill_contours': True,
                                                    'levels': levels,
                                                    'plot_datapoints': False,
                                                    },
                                      fig=existing_fig,
                                      model_idx=m,
                                      title_idx=title_idx,
                                      two_sigma_upper_limits=upper_limits_list[m],
                                      two_sigma_lower_limits=lower_limits_list[m],
                                      title_vertical_padding=title_vertical_padding,
                                      alpha_hist=alpha_hist_list[m],
                                      alpha_hist_edge=alpha_hist_edge,
                                      dark_mode=dark_mode,
                                     )

            existing_fig[0].text(0.7, (0.75 + 0.05 * m),
                                 model_display_names[m],
                                 horizontalalignment='left',
                                 fontsize=annotation_text_size,
                                 color=colour_schemes[m],
                                 )

        # Unpack figure containing all overplotted models
        fig = existing_fig[0]

        # Save corner plot in results directory
        if (save_fig == True):

            if (overplot_name is None):
                overplot_name = ''
                for model_display_name in model_display_names:
                    overplot_name += model_display_name + '_'
                results_prefix = output_dir + 'results/' + overplot_name
            else:
                results_prefix = output_dir + 'results/' + overplot_name + '_'

            fig.savefig(results_prefix + 'corner_overplot.pdf', bbox_inches = 'tight',
                        facecolor = fig.get_facecolor())

        return fig
