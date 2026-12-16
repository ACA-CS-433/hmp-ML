"""Classes for several probability distributions (Gamma, Lognormal, Wald, Weibull)."""

import numpy as np
from scipy.special import gamma as gamma_func
from scipy.stats import gamma, invgauss, lognorm, weibull_min


def _weighted_mean(values: np.ndarray, weights: np.ndarray, func=None) -> float:
    """Mean of ``func(values)`` weighted by ``weights``, ignoring zero-weight entries.

    Zero-weight entries are dropped before applying ``func`` so that, e.g.,
    ``log(0)`` or ``1/0`` at an impossible duration does not produce NaN.
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    keep = weights > 0
    values = values[keep] if func is None else func(values[keep])
    return float(np.sum(weights[keep] * values) / np.sum(weights[keep]))


_MSTEP_DOC = """
        Exact M-step of the scale for a fixed shape (continuous approximation).

        Maximizes ``sum_d w(d) log f(d; shape, scale)`` over the scale, where ``f`` is
        the continuous density. The discrete pmf used by HMP is ``f`` normalized over
        the sample grid, so this is an approximation that is very accurate when the
        scale is large compared to one sample; the exact discrete maximizer is
        obtained numerically by ``EventModel`` with ``time_mstep="numerical"``.

        Parameters
        ----------
        durations : np.ndarray
            Durations (in samples) at which the density is evaluated.
        weights : np.ndarray
            Non-negative weights of each duration, e.g. the posterior probabilities
            ``P(d_j = d | data)`` summed over trials. Need not be normalized.

        Returns
        -------
        float
            The scale maximizing the weighted log-density.
"""


class Gamma():
    """
    Define a gamma distribution.

    This class represents a gamma distribution with a specified shape parameter.

    Parameters
    ----------
    shape : float, optional
        The shape parameter of the gamma distribution (default is 2).

    Attributes
    ----------
    shape : float
        The shape parameter of the gamma distribution.
    pdf : function
        The probability density function from `scipy.stats.gamma`.
    shift: int
        An integer by which to shift the distribution so that
        ``(p(0) <- p(shift), p(1) <- p(1 + shift), ..., p(D) <- p(D + shift)``). Default is 1

    Methods
    -------
    scale_to_mean(scale: float) -> float
        Compute the mean of the distribution given a scale parameter.
    mean_to_scale(mean: float) -> float
        Compute the scale parameter of the distribution given a mean.
    """

    def __init__(self, shape=2):
        self.shape = shape
        self.pdf = gamma.pdf
        self.shift = 1

    def scale_to_mean(self, scale: float) -> float:
        """
        Compute the mean associated with a given scale and shape parameters.

        Parameters
        ----------
        scale : float
            The scale parameter of the distribution.

        Returns
        -------
        float
            The calculated mean value.
        """
        return scale * self.shape

    def mean_to_scale(self, mean: float) -> float:
        """
        Compute the scale associated with a given mean and shape.

        Parameters
        ----------
        mean : float
            The mean value of the distribution.

        Returns
        -------
        float
            The calculated scale parameter.
        """
        return mean / self.shape

    def mstep_scale(self, durations: np.ndarray, weights: np.ndarray) -> float:  # noqa: D102
        # d/ds [-d/s - k log s] = 0  =>  s = E_w[d] / k
        return _weighted_mean(durations, weights) / self.shape

    mstep_scale.__doc__ = _MSTEP_DOC


class Lognormal():
    """
    Define a Lognormal distribution.

    Parameters
    ----------
    shape : float
        The shape parameter of the lognormal distribution.

    Attributes
    ----------
    shape : float
        The shape parameter of the distribution.
    pdf : function
        The probability density function from `scipy.stats.lognorm`.
    shift: int
        An integer by which to shift the distribution so that
        ``(p(0) <- p(shift), p(1) <- p(1 + shift), ..., p(D) <- p(D + shift)``). Default is 1

    Methods
    -------
    scale_to_mean(scale: float) -> float
        Compute the mean of the distribution given a scale parameter.
    mean_to_scale(mean: float) -> float
        Compute the scale parameter of the distribution given a mean.
    """

    def __init__(self, shape):
        self.shape = shape
        self.pdf = lognorm.pdf
        self.shift = 1

    def scale_to_mean(self, scale: float) -> float:
        """
        Compute the mean associated with a given scale and shape parameters.

        Parameters
        ----------
        scale : float
            The scale parameter of the distribution.

        Returns
        -------
        float
            The calculated mean value.
        """
        return scale * np.exp(self.shape**2 / 2)

    def mean_to_scale(self, mean: float) -> float:
        """
        Compute the scale associated with a given mean and shape.

        Parameters
        ----------
        mean : float
            The mean value of the distribution.

        Returns
        -------
        float
            The calculated scale parameter.
        """
        return mean / np.exp(self.shape**2 / 2)

    def mstep_scale(self, durations: np.ndarray, weights: np.ndarray) -> float:  # noqa: D102
        # log d ~ N(log s, shape^2)  =>  s = exp(E_w[log d])  (weighted geometric mean)
        return float(np.exp(_weighted_mean(durations, weights, np.log)))

    mstep_scale.__doc__ = _MSTEP_DOC

class Wald():
    """
    Define a Wald distribution (aka inverse Gaussian).

    Parameters
    ----------
    shape : float
        The shape parameter of the Wald distribution.

    Attributes
    ----------
    shape : float
        The shape parameter of the distribution.
    pdf : function
        The probability density function from `scipy.stats.invgauss`.
    shift: int
        An integer by which to shift the distribution so that
        ``(p(0) <- p(shift), p(1) <- p(1 + shift), ..., p(D) <- p(D + shift)``). Default is 1

    Methods
    -------
    scale_to_mean(scale: float) -> float
        Compute the mean of the distribution given a scale parameter.
    mean_to_scale(mean: float) -> float
        Compute the scale parameter of the distribution given a mean.
    """

    def __init__(self, shape):
        self.shape = shape
        self.pdf = invgauss.pdf
        self.shift = 1

    def scale_to_mean(self, scale: float) -> float:
        """
        Compute the mean associated with a given scale and shape parameters.

        Parameters
        ----------
        scale : float
            The scale parameter of the distribution.

        Returns
        -------
        float
            The calculated mean value.
        """
        return scale * self.shape

    def mean_to_scale(self, mean: float) -> float:
        """
        Compute the scale associated with a given mean and shape.

        Parameters
        ----------
        mean : float
            The mean value of the distribution.

        Returns
        -------
        float
            The calculated scale parameter.
        """
        return mean / self.shape

    def mstep_scale(self, durations: np.ndarray, weights: np.ndarray) -> float:  # noqa: D102
        # invgauss(mu, scale=s) is an inverse Gaussian of mean mu*s and shape lambda = s.
        # d/ds E_w[log f] = 0  <=>  E_w[1/d] s^2 - s - E_w[d] / mu^2 = 0 (positive root)
        mean_d = _weighted_mean(durations, weights)
        mean_inv_d = _weighted_mean(durations, weights, np.reciprocal)
        return float(
            (1 + np.sqrt(1 + 4 * mean_d * mean_inv_d / self.shape**2)) / (2 * mean_inv_d)
        )

    mstep_scale.__doc__ = _MSTEP_DOC

class Weibull():
    """
    Define a Weibull distribution.

    Parameters
    ----------
    shape : float
        The shape parameter of the Wald distribution.

    Attributes
    ----------
    shape : float
        The shape parameter of the distribution.
    pdf : function
        The probability density function from `scipy.stats.weibull_min`.
    shift: int
        An integer by which to shift the distribution so that
        ``(p(0) <- p(shift), p(1) <- p(1 + shift), ..., p(D) <- p(D + shift)``). Default is 0

    Methods
    -------
    scale_to_mean(scale: float) -> float
        Compute the mean of the distribution given a scale parameter.
    mean_to_scale(mean: float) -> float
        Compute the scale parameter of the distribution given a mean.
    """

    def __init__(self, shape):
        self.shape = shape
        self.pdf = weibull_min.pdf
        self.gamma_func = gamma_func
        self.shift = 0

    def scale_to_mean(self, scale: float) -> float:
        """
        Compute the mean associated with a given scale and shape parameters.

        Parameters
        ----------
        scale : float
            The scale parameter of the distribution.

        Returns
        -------
        float
            The calculated mean value.
        """
        return scale * self.gamma_func(1 + 1 / self.shape)

    def mean_to_scale(self, mean: float) -> float:
        """
        Compute the scale associated with a given mean and shape.

        Parameters
        ----------
        mean : float
            The mean value of the distribution.

        Returns
        -------
        float
            The calculated scale parameter.
        """
        return mean / self.gamma_func(1 + 1 / self.shape)

    def mstep_scale(self, durations: np.ndarray, weights: np.ndarray) -> float:  # noqa: D102
        # d/ds [-k log s - (d/s)^k] = 0  =>  s = E_w[d^k]^(1/k)
        mean_dk = _weighted_mean(durations, weights, lambda d: d**self.shape)
        return float(mean_dk ** (1 / self.shape))

    mstep_scale.__doc__ = _MSTEP_DOC
