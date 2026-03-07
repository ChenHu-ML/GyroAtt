from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
from .functional import (
    b2gr_tangent,
    cayley_map,
    commutator,
    gr_identity_onb,
    gr_identity_pp,
    gr_pp2onb,
    inner_product,
)

class GrassmannianOBN(nn.Module):

    def __init__(self, n: int, p: int, eps: float = 1e-8):
        super().__init__()
        self.n, self.p, self.eps = n, p, eps
        self.register_buffer('identity', gr_identity_onb(n, p))


    @staticmethod
    def qr_flipped(x: torch.Tensor) -> torch.Tensor:
        """ QR decomposition with sign flipping to ensure positive diagonals in R."""
        Q, R = torch.linalg.qr(x)
        flip = torch.where(torch.diagonal(R, dim1=-2, dim2=-1) < 0, -1.0, 1.0)
        return Q * flip.unsqueeze(-2)


    def random(self, *shape):
        *batch, n, p = shape
        mat = torch.randn(*batch, n, p, device=self.identity.device, dtype=self.identity.dtype)
        return torch.linalg.qr(mat)[0]


    @staticmethod
    def geo_dist_to_id(U: torch.Tensor, keepdim=False, eps=1e-3) -> torch.Tensor:
        s = torch.linalg.svdvals(U[..., :U.size(-1), :]).clamp(eps, 1 - eps)
        return torch.norm(s.acos(), dim=-1, keepdim=keepdim)


    @staticmethod
    def dist(x: torch.Tensor, y: torch.Tensor, keepdim=False, eps=1e-3):
        """Compute the distance between x[*,n,p] and y[*,n,p] on the Grassmann manifold."""
        s = torch.linalg.svdvals(x.transpose(-2, -1) @ y).clamp(-1 + eps, 1 - eps)
        return torch.norm(s.acos(), dim=-1, keepdim=keepdim)


    def logmap(self, x: torch.Tensor, y: torch.Tensor, is_return_tuple=False):
        """Log_{x}(y) = U @ Theta @ V^{T}, where U @ S @ V = thinSVD(x^{T} @ y), Theta = arctan(S)"""
        if torch.allclose(x, y, atol=self.eps):
            delta = y - y.detach()
            if is_return_tuple:
                eye = torch.eye(x.shape[-1], device=x.device)
                return eye, torch.zeros_like(x[..., -1]), eye
            return delta

        Bt = torch.linalg.pinv(y.transpose(-2, -1) @ x) @ (
                    y.transpose(-2, -1) - y.transpose(-2, -1) @ x @ x.transpose(-2, -1))
        u, s, vh = torch.linalg.svd(Bt.transpose(-2, -1), full_matrices=False)
        return (u, s.atan(), vh) if is_return_tuple else u * s.atan().unsqueeze(-2) @ vh

    def logmap_id(self, x, is_lower_part=False):

        if torch.allclose(x, self.identity, atol=self.eps):
            delta = x - x.detach()
            return delta[..., x.shape[-1]:, :] if is_lower_part else delta

        p = x.shape[-1]
        Bt = x[..., p:, :] @ torch.linalg.pinv(x[..., :p, :])
        u, s, vh = torch.linalg.svd(Bt, full_matrices=False)
        delta = u * torch.atan(s).unsqueeze(-2) @ vh

        if is_lower_part:
            return delta
        upper = torch.zeros(*x.shape[:-2], p, p, dtype=x.dtype, device=x.device)
        return torch.cat([upper, delta], dim=-2)


    def expmap(self, x, y):
        u, s, vh = torch.linalg.svd(y, full_matrices=False)
        return self.qr_flipped(((x @ vh.transpose(-2, -1)) * s.cos().unsqueeze(-2) + u * s.sin().unsqueeze(-2)) @ vh)


    def expmap_id(self, x):
        # u, s, vh = torch.linalg.svd(x, full_matrices=False)
        # v = vh.transpose(-2, -1)
        # return torch.cat([v * s.cos().unsqueeze(-2) @ vh, u * s.sin().unsqueeze(-2) @ vh], dim=-2)
        return self.expmap(self.identity, x)


    def geodesic(self, u0: torch.Tensor, u1: torch.Tensor, t: float) -> torch.Tensor:
        """ The geodesic from U0 to U1 with single svd"""
        u, s, vh = self.logmap(u0, u1, is_return_tuple=True)
        s_new = t * s
        return ((u0 @ vh.transpose(-2, -1)) * s_new.cos().unsqueeze(-2) + u * s_new.sin().unsqueeze(-2)) @ vh




class GrassmannianPP(nn.Module):

    def __init__(self, n, p, eps=1e-8):
        super().__init__()
        self.n, self.p = n, p
        self.ONB = GrassmannianOBN(n, p, eps)
        self.register_buffer("identity", gr_identity_pp(n, p))


    def dist_to_id(self, x: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
        return self.ONB.geo_dist_to_id(gr_pp2onb(x, self.p), keepdim=keepdim)

    def dist(self, x: torch.Tensor, y: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
        return self.ONB.dist(gr_pp2onb(x, self.p), gr_pp2onb(y, self.p), keepdim=keepdim)

    @staticmethod
    def expmap(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mid = cayley_map(commutator(y, x))
        return mid @ x @ mid.transpose(-1, -2)

    def expmap_id(self, x: torch.Tensor) -> torch.Tensor:
        return self.expmap(self.identity, x)

    def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if torch.allclose(x, y, atol=1e-8):
            return torch.zeros_like(x)
        U, V = gr_pp2onb(x, self.p), gr_pp2onb(y, self.p)
        mid = self.ONB.logmap(U, V)
        return U @ mid.transpose(-2, -1) + mid @ U.transpose(-2, -1)

    def logmap_id(self, y: torch.Tensor) -> torch.Tensor:
        V = gr_pp2onb(y, self.p)
        mid = self.ONB.logmap_id(V)
        return self.ONB.identity @ mid.transpose(-2, -1) + mid @ self.ONB.identity.transpose(-2, -1)

    def transp(self, x: torch.Tensor, y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        mid = commutator(v, x)
        return cayley_map(mid) @ self.logmap(x, y) @ cayley_map(-mid).transpose(-2, -1)


class GrassmannianOBNGyro(GrassmannianOBN):
    def __init__(self, n, p, eps=1e-8):
        super().__init__(n=n, p=p, eps=eps)

    @staticmethod
    def left_addition_skew(x, y, is_inverse: bool = False):
        return cayley_map(-x if is_inverse else x) @ y

    def gr_scaling(self, x: torch.Tensor, weight: float) -> torch.Tensor:
        B = self.logmap_id(x, is_lower_part=True)
        return cayley_map(b2gr_tangent(weight * B))[..., : self.p]

    def get_omega(self, U: torch.Tensor) -> torch.Tensor:
        return b2gr_tangent(self.logmap_id(U, is_lower_part=True))

    def left_addition_gr(
        self, x: torch.Tensor, y: torch.Tensor, is_inverse: bool = False
    ) -> torch.Tensor:
        return self.left_addition_skew(self.get_omega(x), y, is_inverse)

    def gyro_scalar_product(self, t: float, x: torch.Tensor) -> torch.Tensor:
        return cayley_map(t * self.get_omega(x))[..., : x.shape[-1]]

    def gyro_inner(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return inner_product(self.logmap_id(x), self.logmap_id(y))

    def gyro_cosine_similarity(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        tx, ty = self.logmap_id(x), self.logmap_id(y)
        return inner_product(tx, ty) / (inner_product(tx, tx) * inner_product(ty, ty))


class GrassmannianPPGyro(GrassmannianPP):
    def __init__(self, n, p, eps=1e-8):
        super().__init__(n, p, eps)

    @staticmethod
    def left_addition_skew(
        x: torch.Tensor, y: torch.Tensor, is_inverse: bool = False
    ) -> torch.Tensor:
        o = cayley_map(-x if is_inverse else x)
        return o @ y @ o.transpose(-2, -1)

    def gyro_scaling(self, x: torch.Tensor, weight: float) -> torch.Tensor:
        omega = b2gr_tangent(weight * self.logmap_id(x))
        orth = cayley_map(omega)
        return orth[..., : self.p] @ orth[..., self.p :, :]

    def left_addition_gr(
        self, x: torch.Tensor, y: torch.Tensor, is_inverse: bool = False
    ) -> torch.Tensor:
        return self.left_addition_skew(self.logmap_id(x), y, is_inverse)

    def gyro_scalarproduct(self, t: float, x: torch.Tensor) -> torch.Tensor:
        orth = cayley_map(t * self.logmap_id(x))
        return orth[..., : self.p] @ orth[..., self.p :, :]
