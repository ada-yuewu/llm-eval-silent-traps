"""Two-sided 95% intervals for paired audits. All quantiles use binary64."""

from math import exp, lgamma, log, log1p, sqrt

from ._checks import finite

Interval = tuple[float, float]


def percentile_interval(samples: list[float]) -> Interval:
    """Linearly interpolate at indices p * (draws - 1)."""
    samples.sort()

    def quantile(p: float) -> float:
        k = p * (len(samples) - 1)
        i = int(k)
        return finite(samples[i] * (1 - (k - i)) + samples[i + 1] * (k - i))

    return quantile(0.025), quantile(0.975)


def _fraction(a: float, b: float, x: float) -> float:
    """Incomplete beta continued fraction by modified Lentz iteration."""

    def protect(v: float) -> float:
        return v if abs(v) >= 1e-300 else 1e-300

    c = 1.0
    d = 1 / protect(1 - (a + b) * x / (a + 1))
    result = d
    for m in range(1, 10001):
        t = a + 2 * m
        even = m * (b - m) * x / ((t - 1) * t)
        odd = -(a + m) * (a + b + m) * x / (t * (t + 1))
        for coefficient in (even, odd):
            d = 1 / protect(1 + coefficient * d)
            c = protect(1 + coefficient / c)
            delta = c * d
            result *= delta
        if abs(delta - 1) <= 2e-15:
            return result
    raise ArithmeticError("incomplete beta failed to converge")


def _beta_quantile(p: float, a: float, b: float) -> float:
    """Invert the regularized incomplete beta function on the unit interval."""
    scale = lgamma(a + b) - lgamma(a) - lgamma(b)
    lo, hi = 0.0, 1.0
    for _ in range(100):
        x = (lo + hi) / 2
        if x in (lo, hi):
            break
        factor = exp(scale + a * log(x) + b * log1p(-x))
        if x < (a + 1) / (a + b + 2):
            cdf = factor * _fraction(a, b, x) / a
        else:
            cdf = 1 - factor * _fraction(b, a, 1 - x) / b
        if cdf < p:
            lo = x
        else:
            hi = x
    return (lo + hi) / 2


def clopper_pearson(k: int, n: int) -> Interval:
    """Equal-tailed exact binomial limits, inclusive at k = 0 or n."""
    lo = _beta_quantile(0.025, k, n - k + 1) if k else 0.0
    hi = 1 - _beta_quantile(0.025, n - k, k + 1) if k < n else 1.0
    return lo, hi


def student_interval(center: float, se: float, df: float) -> Interval:
    """If T has df degrees of freedom then df/(df + T²) is Beta(df/2, 1/2)."""
    if se == 0:
        return center, center
    x = _beta_quantile(0.05, df / 2, 0.5)
    width = se * sqrt(df * (1 - x) / x)
    return finite(center - width), finite(center + width)
