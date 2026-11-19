"""Error domains: each attribute group is compared in the domain its renderer consumes.

`dom` maps stored values to that domain, `inv` maps back to stored values, `err` is the L2 error used
for the quantization-error table e_g(b), and `pnorm` the normalized MSE used by parameter-fidelity design P.
Rotations are compared as unit quaternions, sign-invariant (q ~ -q).

The three asset families store attributes slightly differently, hence three small domain definitions.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


def _sigmoid_clipped(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def _logit(y):
    c = np.clip(y, 1e-7, 1 - 1e-7)
    return np.log(c / (1 - c))


def _qn(x):
    x = np.asarray(x, np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _rot_err(a, b):
    qa, qb = _qn(a), _qn(b)
    d = np.minimum(np.sum((qa - qb) ** 2, 1), np.sum((qa + qb) ** 2, 1))
    return float(np.sqrt(d.sum()))


class Domain:
    """Base class; subclasses define dom/inv for their attribute naming."""

    def dom(self, g, x):
        raise NotImplementedError

    def inv(self, g, y):
        raise NotImplementedError

    def err(self, g, a, b):
        if g == 'rotation':
            return _rot_err(a, b)
        return float(np.linalg.norm(self.dom(g, a) - self.dom(g, b)))

    def pnorm(self, g, a, b):
        """Normalized MSE: mean squared error divided by the reference attribute's variance in its error domain."""
        if g == 'rotation':
            return self.err(g, a, b) ** 2 / a.size / max(float(np.var(_qn(b))), 1e-12)
        x, y = self.dom(g, a), self.dom(g, b)
        return float(np.mean((x - y) ** 2) / max(float(np.var(y)), 1e-12))

    # perturbation domain used by sensitivity calibration (rotation: normalized quaternion)
    def pdom(self, g, x):
        return _qn(x) if g == 'rotation' else self.dom(g, x)

    def pinv(self, g, y):
        return np.asarray(y, np.float32) if g == 'rotation' else self.inv(g, y)


class HRAvatarDomain(Domain):
    """HRAvatar: opacity through the sigmoid, every other stored attribute raw."""

    def dom(self, g, x):
        return _sigmoid(x) if g == 'opacity' else np.asarray(x, np.float64)

    def inv(self, g, y):
        if g == 'opacity':
            return _logit(y).astype(np.float32)
        return np.asarray(y, np.float32)


class GaussianAvatarsDomain(Domain):
    """GaussianAvatars: signed-log1p positions, unit-quaternion rotations, sigmoid opacity."""

    def dom(self, g, x):
        x = np.asarray(x, np.float64)
        if g == 'xyz':
            return _signed_log1p(x)
        if g == 'rotation':
            return x / np.linalg.norm(x, axis=1, keepdims=True)
        if g == 'opacity':
            return _sigmoid(x)
        return x

    def inv(self, g, y):
        if g == 'xyz':
            return (np.sign(y) * np.expm1(np.abs(y))).astype(np.float32)
        if g == 'opacity':   # same double clipping as the GaussianAvatars packet code (1e-7, then float32 eps)
            eps = np.finfo(np.float32).eps
            c = np.clip(np.clip(y, 1e-7, 1 - 1e-7), eps, 1.0 - eps)
            return np.log(c / (1.0 - c)).astype(np.float32)
        return np.asarray(y, np.float32)

    def pdom(self, g, x):
        return self.dom(g, x)

    def pinv(self, g, y):
        return self.inv(g, y)


class R3DGDomain(Domain):
    """Relightable 3D Gaussians: signed-log1p positions, clipped sigmoid opacity, unit-quaternion rotations."""

    def dom(self, g, x):
        x = np.asarray(x, np.float64)
        if g == 'xyz':
            return _signed_log1p(x)
        if g == 'opacity':
            return _sigmoid_clipped(x)
        if g == 'rotation':
            return _qn(x)
        return x

    def inv(self, g, y):
        if g == 'xyz':
            return (np.sign(y) * np.expm1(np.abs(y))).astype(np.float32)
        if g == 'opacity':
            return _logit(y).astype(np.float32)
        return np.asarray(y, np.float32)

    def pdom(self, g, x):
        return self.dom(g, x)

    def pinv(self, g, y):
        return self.inv(g, y)


DOMAINS = {'hravatar': HRAvatarDomain(), 'gaussianavatars': GaussianAvatarsDomain(), 'r3dg': R3DGDomain()}
