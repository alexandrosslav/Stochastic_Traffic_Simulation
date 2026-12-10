r"""Gaussian-process emulator with ARD RBF kernel, fitted by marginal likelihood.

$f\sim GP(0,\,s^2 k)$, $k(x,x')=\exp(-\tfrac12\sum_j (x_j-x_j')^2/\ell_j^2)$, noisy
observations $y=f+\varepsilon$, $\varepsilon\sim N(0,\sigma_n^2)$. Inputs are mapped to
the unit cube by the supplied bounds and outputs are standardised. The leave-one-out
predictions use the closed form $\mu_i=y_i-[K^{-1}y]_i/[K^{-1}]_{ii}$.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


class GP:
    def __init__(self, bounds):
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)

    def unit(self, X):
        return (np.atleast_2d(X) - self.lo) / (self.hi - self.lo)

    def _kernel(self, A, B, log_ell, log_s2):
        d = (A[:, None, :] - B[None, :, :]) / np.exp(log_ell)
        return np.exp(log_s2) * np.exp(-0.5 * (d**2).sum(-1))

    def _nlml(self, params, X, y):
        d = X.shape[1]
        K = self._kernel(X, X, params[:d], params[d]) + (np.exp(params[d + 1]) + 1e-8) * np.eye(len(X))
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        alpha = cho_solve(c, y)
        return 0.5 * y @ alpha + np.log(np.diag(c[0])).sum()

    def fit(self, X, y):
        X = self.unit(X)
        y = np.asarray(y, dtype=float)
        self.y_mean, self.y_std = y.mean(), y.std() or 1.0
        z = (y - self.y_mean) / self.y_std
        d = X.shape[1]
        start = np.r_[np.full(d, np.log(0.5)), 0.0, np.log(0.05)]
        bounds = [(np.log(0.05), np.log(20.0))] * d + [(np.log(0.1), np.log(10.0)),
                                                       (np.log(1e-4), np.log(1.0))]
        best = minimize(self._nlml, start, args=(X, z), method="L-BFGS-B", bounds=bounds)
        self.params, self.X, self.z = best.x, X, z
        K = self._kernel(X, X, best.x[:d], best.x[d]) + (np.exp(best.x[d + 1]) + 1e-8) * np.eye(len(X))
        self.chol = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.chol, z)
        self.K_inv = cho_solve(self.chol, np.eye(len(X)))
        return self

    def predict(self, Xs, noise=False):
        d = self.X.shape[1]
        Ks = self._kernel(self.unit(Xs), self.X, self.params[:d], self.params[d])
        mean = Ks @ self.alpha
        var = np.exp(self.params[d]) - np.einsum("ij,jk,ik->i", Ks, self.K_inv, Ks)
        if noise:
            var = var + np.exp(self.params[d + 1])
        return mean * self.y_std + self.y_mean, np.maximum(var, 1e-12) * self.y_std**2

    def loo_r2(self):
        diag = np.diag(self.K_inv)
        loo = self.z - (self.K_inv @ self.z) / diag
        return float(1.0 - ((self.z - loo) ** 2).sum() / (self.z**2).sum())

    def lengthscales(self):
        return np.exp(self.params[: self.X.shape[1]])

    def noise_fraction(self):
        """Estimated noise variance as a share of total standardised variance."""
        noise, signal = np.exp(self.params[-1]), np.exp(self.params[-2])
        return float(noise / (noise + signal))
