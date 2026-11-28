"""Censored heteroscedastic distributional boosting (CHD-Boost), LightGBM backend.

y = ln(concentration). A record is either exact (y observed) or left-censored
(y <= ln DL, reported with qualifier "<"). The model boosts two outputs,
mu(x) and s(x) = ln sigma(x), of a Gaussian latent ln-concentration under the
censored (Tobit) likelihood
    exact    : -s - z^2/2,                 z = (y - mu)/sigma
    censored : ln Phi((ln DL - mu)/sigma)
Exceedance probability for ANY threshold T: 1 - Phi((ln T - mu)/sigma).

Two outputs are obtained with LightGBM's num_class=2 custom-objective trick
(one tree per output per round). Ablation switches:
    censored=False       -> non-detects treated as exact values at DL (substitution)
    heteroscedastic=False-> sigma constant (fitted by censored MLE on validation)
"""
import numpy as np
import lightgbm as lgb
from scipy.special import log_ndtr, ndtr

LOG_2PI = np.log(2 * np.pi)


def censored_nll(y, cens, mu, s):
    sig = np.exp(s)
    z = (y - mu) / sig
    ll = np.where(cens, log_ndtr(z), -s - 0.5 * z ** 2 - 0.5 * LOG_2PI)
    return -ll


def _grad_hess(y, cens, mu, s, het=True, sigma_damp=1.0):
    s = np.clip(s, -4.0, 3.0)
    sig = np.exp(s)
    z = (y - mu) / sig
    n = len(y)
    g = np.zeros((n, 2)); h = np.zeros((n, 2))
    unc = ~cens
    g[unc, 0] = -z[unc] / sig[unc]
    h[unc, 0] = 1.0 / sig[unc] ** 2
    g[unc, 1] = 1.0 - z[unc] ** 2
    h[unc, 1] = 2.0
    if cens.any():
        zc = z[cens]
        lam = np.exp(-0.5 * zc ** 2 - 0.5 * LOG_2PI - log_ndtr(zc))  # phi/Phi
        g[cens, 0] = lam / sig[cens]
        h[cens, 0] = np.maximum(lam * (zc + lam), 1e-3) / sig[cens] ** 2
        g[cens, 1] = lam * zc
        h[cens, 1] = np.maximum(lam * (zc + lam) * zc ** 2, 0.05)
    h[:, 1] *= sigma_damp  # damped Newton step for the log-sigma head
    if not het:
        g[:, 1] = 0.0; h[:, 1] = 1.0
    return g, h


class CHDBoost:
    def __init__(self, n_estimators=3000, learning_rate=0.03, num_leaves=31,
                 min_child_samples=30, subsample=0.8, colsample_bytree=0.7,
                 reg_lambda=1.0, early_stopping_rounds=150, seed=0,
                 censored=True, heteroscedastic=True, n_jobs=16, sigma_damp=1.0):
        self.params = dict(num_class=2, learning_rate=learning_rate, num_leaves=num_leaves,
                           min_child_samples=min_child_samples, bagging_fraction=subsample,
                           bagging_freq=1, feature_fraction=colsample_bytree,
                           lambda_l2=reg_lambda, seed=seed, num_threads=n_jobs,
                           verbose=-1, metric="None")
        self.n_estimators = n_estimators
        self.esr = early_stopping_rounds
        self.censored = censored
        self.het = heteroscedastic
        self.sigma_damp = sigma_damp

    def fit(self, X, y, cens, X_val=None, y_val=None, cens_val=None):
        y = np.asarray(y, float)
        cens = np.asarray(cens, bool) if self.censored else np.zeros(len(y), bool)
        self.base = np.array([y.mean(), np.log(y.std() + 1e-6)])
        n = len(y)
        het = self.het

        def fobj(preds, data):
            P = preds.reshape(n, 2) if preds.ndim == 1 else preds
            self._ndim = preds.ndim
            g, h = _grad_hess(y, cens, P[:, 0], P[:, 1], het, self.sigma_damp)
            return g, h

        dtr = lgb.Dataset(X, label=np.zeros(n), init_score=np.tile(self.base, (n, 1)),
                          free_raw_data=False)
        params = dict(self.params, objective=fobj)
        valid_sets, feval, cb = [], None, []
        if X_val is not None:
            yv = np.asarray(y_val, float); cv = np.asarray(cens_val, bool)
            nv = len(yv)
            dva = lgb.Dataset(X_val, label=np.zeros(nv), init_score=np.tile(self.base, (nv, 1)),
                              reference=dtr)
            valid_sets = [dva]

            def feval(preds, data):
                P = preds.reshape(nv, 2) if preds.ndim == 1 else preds
                return "cnll", float(np.mean(censored_nll(yv, cv, P[:, 0],
                                                          np.clip(P[:, 1], -4, 3)))), False
            cb = [lgb.early_stopping(self.esr, verbose=False)]
        self.booster = lgb.train(params, dtr, num_boost_round=self.n_estimators,
                                 valid_sets=valid_sets, feval=feval, callbacks=cb)
        self.best_iter = self.booster.best_iteration or self.n_estimators
        if not het and X_val is not None:  # constant sigma by censored MLE on validation
            mu_v, _ = self._raw(X_val)
            grid = np.exp(np.linspace(-2.5, 1.5, 120))
            nll = [censored_nll(yv, cv, mu_v, np.full(nv, np.log(gs))).mean() for gs in grid]
            self.sigma_const = grid[int(np.argmin(nll))]
        return self

    def _raw(self, X):
        P = self.booster.predict(X, raw_score=True, num_iteration=self.best_iter)
        P = np.asarray(P).reshape(-1, 2) + self.base
        return P[:, 0], np.clip(P[:, 1], -4, 3)

    def predict_dist(self, X):
        mu, s = self._raw(X)
        sig = np.exp(s)
        if not self.het and hasattr(self, "sigma_const"):
            sig = np.full_like(mu, self.sigma_const)
        return mu, sig

    def prob_exceed(self, X, thr):
        mu, sig = self.predict_dist(X)
        return 1.0 - ndtr((np.log(thr) - mu) / sig)
