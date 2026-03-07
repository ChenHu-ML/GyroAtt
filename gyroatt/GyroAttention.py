import torch
import math
import torch.nn as nn
from math import sqrt
from typing import Any

from .functional import inner_product
from .functional import OrthMapFunction, gr_identity_onb, cayley_map, b2gr_tangent, matrix2skew, matrix2dial_on
from .GrassmannGyro import GrassmannianPPGyro, GrassmannianOBNGyro
from .SPDGyro import SPDLEMGyro, SPDAIMGyro, SPDLCMGyro, SPDOperator
from .GrassmannGyro import GrassmannianOBN
from . import functional



class ProjMap(nn.Module):
    def __init__(self):
        super(ProjMap, self).__init__()

    def forward(self, x):
        return x @ x.transpose(-1, -2)

class OrthMap(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        return OrthMapFunction.apply(x, self.p)

    # def forward(self, x):
    #     u, _, _ = torch.linalg.svd(x)
    #     return u[..., :self.p]


class PSPDComposition(GrassmannianOBN):
    def __init__(self, n, p, momentum=0.1):
        super(PSPDComposition, self).__init__(n, p)
        self.p, self.momentum = p, momentum
        self.running_mean = gr_identity_onb(n, p).to(torch.device('cuda'))
        self.orth = OrthMap(p)

    def gr_mean(self, x: torch.Tensor, karcher_steps: int = 1) -> torch.Tensor:
        with torch.no_grad():
            x = x.view(-1, x.shape[-2], x.shape[-1])
            mean_gr = x[0, :, :]
            for i in range(karcher_steps):
                mean_log = self.logmap(mean_gr, x).mean(dim=-3)
                mean_gr = self.expmap(mean_gr, mean_log)
            return mean_gr

    @staticmethod
    def gr_canonicalize(gr, spd, mean):
        y, _, v = torch.linalg.svd(gr.transpose(-1, -2) @ mean)
        gr_canon = gr @ y
        spd_canon = v.transpose(-1, -2) @ gr_canon.transpose(-1, -2) @ spd @ gr_canon @ v
        return gr_canon, spd_canon

    def forward(self, x):
        # gr = self.orth(x)
        # val = torch.linalg.svdvals(x)[..., :self.p]
        # u, s, _ = torch.linalg.svd(x)
        s, u = torch.linalg.eigh(x)
        gr = u[..., :self.p]
        val = s[..., :self.p]
        pspd = gr * val.unsqueeze(-2) @ gr.transpose(-1, -2)
        with torch.no_grad():
            mean = self.gr_mean(gr) if self.training else self.running_mean.data
            if self.training:
                self.running_mean.data = self.geodesic(self.running_mean.data, mean, self.momentum)
        return self.gr_canonicalize(gr, pspd, mean)


class GyroGrAttention(GrassmannianOBNGyro):
    def __init__(self, n, p):
        super(GyroGrAttention, self).__init__(n, p)
        self.q_morphism_1 = nn.Parameter(torch.rand((p, p), dtype=torch.double) * 2 - 1.0)
        self.q_morphism_2 = nn.Parameter(torch.rand((n - p, n - p), dtype=torch.double) * 2 - 1.0)
        self.k_morphism_1 = nn.Parameter(torch.rand((p, p), dtype=torch.double) * 2 - 1.0)
        self.k_morphism_2 = nn.Parameter(torch.rand((n - p, n - p), dtype=torch.double) * 2 - 1.0)
        self.v_morphism_1 = nn.Parameter(torch.rand((p, p), dtype=torch.double) * 2 - 1.0)
        self.v_morphism_2 = nn.Parameter(torch.rand((n - p, n - p), dtype=torch.double) * 2 - 1.0)
        self.v_bias = nn.Parameter(torch.randn((p, n - p), dtype=torch.double) * 2 - 1.0)

    @staticmethod
    def morphism(x1: torch.Tensor, x2: torch.Tensor, y: torch.Tensor) -> torch:
        orth_mat = matrix2dial_on(matrix2skew(x1), matrix2skew(x2))
        return orth_mat @ y

    def transform(self, x):
        q = self.morphism(self.q_morphism_1, self.q_morphism_2, x)
        k = self.morphism(self.k_morphism_1, self.k_morphism_2, x)
        v = self.morphism(self.v_morphism_1, self.v_morphism_2, x)
        return q, k, v

    # def cal_w_mean(self, W, V, karcher_steps=1):
    #     """
    #     Input: X is a batch of Gramanniann matrices (b,c,n,p) to weighted average.
    #            W is a batch of weight matrices (b,c,c)
    #            karcher_steps is the iteration number of Karcher flow
    #     """
    #     output = V
    #     W = W.double().unsqueeze(-1).unsqueeze(-1)
    #     for _ in range(karcher_steps):
    #         x_log = self.logmap_id(V)
    #         output = x_log.unsqueeze(2) * W
    #         output = self.expmap_id(output.sum(dim=1))
    #     return output

    def fuse(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        output = self.cal_w_mean(weight, x)
        output = self.left_addition_skew(b2gr_tangent(self.v_bias), output)
        return output

    def forward(self, x):
        q, k, v = self.transform(x)
        att_energy = self.dist(q.unsqueeze(1), k.unsqueeze(2))
        att_prob = nn.Softmax(dim=-2)(1 / (1 + torch.log(1 + att_energy))).transpose(-1, -2)
        return self.fuse(v, att_prob)

    def cal_w_mean(self, W, V, karcher_steps=1):
        """
        Input: X is a batch of Gramanniann matrices (b,c,n,p) to weighted average.
               W is a batch of weight matrices (b,c,c)
               karcher_steps is the iteration number of Karcher flow
        """
        output = torch.zeros_like(V)
        # bs, num_p, size, p, *_ = V.shape
        W = W.double().unsqueeze(-1).unsqueeze(-1)

        for i in range(V.shape[1]):
            output[:, i] = self.cal_w_mean_1(W[:, i], V, i, karcher_steps)
        return output

    def cal_w_mean_1(self, weight, V, i, karcher_steps=1):
        w_mean = V[:, i]
        for _ in range(karcher_steps):
            x_log = torch.zeros_like(V)
            for j in range(V.shape[1]):
                x_log[:, j, :, :] = self.logmap(w_mean, V[:, j, :, :])
            w_mean_log = torch.sum(x_log * weight, dim=1)
            w_mean = self.expmap(w_mean, w_mean_log)
        return w_mean


class SymSPDAttention(SPDOperator):
    def __init__(self, d_in, d_out, device="cuda", dtype=torch.float):
        super().__init__()

        self.d_in,self.d_out, self.device, self.dtype =d_in,d_out, device, dtype
        c1 = 1
        dim2 = d_out * (d_out + 1) // 2
        self.q_fc_z = nn.Parameter((torch.randn((1, dim2, c1, d_in, d_in), dtype=torch.float) * 2 - 1.0) * 1e-3)
        self.q_fc_g = nn.Parameter((torch.randn((1, dim2, c1, d_in, d_in), dtype=torch.float) * 2 - 1.0) * 1e-3)

        self.k_fc_z = nn.Parameter((torch.randn((1, dim2, c1, d_in, d_in), dtype=torch.float) * 2 - 1.0) * 1e-3)
        self.k_fc_g = nn.Parameter((torch.randn((1, dim2, c1, d_in, d_in), dtype=torch.float) * 2 - 1.0) * 1e-3)

        self.v_fc_z = nn.Parameter((torch.randn((1, dim2, c1, d_in, d_in), dtype=torch.float) * 2 - 1.0) * 1e-3)
        self.v_fc_g = nn.Parameter((torch.randn((1, dim2, c1, d_in, d_in), dtype=torch.float) * 2 - 1.0) * 1e-3)

        self.alpha = nn.Parameter((torch.tensor(0).to(self.device, self.dtype)), requires_grad=True)
        self.beta = nn.Parameter((torch.tensor(1).to(self.device, self.dtype)), requires_grad=True)


    @staticmethod
    def matrix2sym(x):
        return 0.5 * (x + x.transpose(-1, -2))

    def cal_w_mean(self, W, x):
        W = W.unsqueeze(-1).unsqueeze(-1)
        mean = x.unsqueeze(2) * W
        return mean.sum(dim=1)

    def v2V(self, v):
        # Separate the diagonal and lower triangular parts
        dim=v.shape[-1]
        n = int((-1 + math.sqrt(1 + 8 * dim)) / 2)
        diag_part = v[..., :n]  # First n elements are the diagonal
        tril_part = v[..., n:]  # The rest are the lower triangular part (excluding diagonal)

        # Create an empty tensor to store the symmetric matrix
        V_new = torch.zeros(*v.shape[:-1], n, n, dtype=v.dtype, device=v.device)

        # Assign the diagonal elements
        diag_indices = torch.arange(n)
        diag_values = diag_part
        V_new[..., diag_indices, diag_indices] = diag_values

        # Indices for the lower triangular part
        tril_indices = torch.tril_indices(n, n, offset=-1)

        # Assign the off-diagonal elements from the tril_part
        V_new[..., tril_indices[0], tril_indices[1]] = tril_part / (2 ** 0.5)

        return V_new + V_new.tril(-1).transpose(-2, -1)

    def rieg_mlr(self, S, Z, gamma):
        X_new = inner_product(S - self.matrix2sym(Z), self.matrix2sym(gamma))
        return X_new.sum(-1)

    def SPD3DConv(self, S, Z, gamma,is_phi_inv=True):
        v = self.rieg_mlr(S, Z.unsqueeze(0), gamma.unsqueeze(0))
        V = self.v2V(v)
        return V

    def transform(self, x):
        x = x.unsqueeze(2).unsqueeze(2)
        q = self.SPD3DConv(x, self.q_fc_z, self.q_fc_g)
        k = self.SPD3DConv(x, self.k_fc_z, self.k_fc_g)
        v = self.SPD3DConv(x, self.v_fc_z, self.v_fc_g)
        return q, k, v

    @staticmethod
    def dist(a: torch.Tensor, b: torch.Tensor, keepdim=False) -> torch.Tensor:
        return torch.norm(a - b, dim=[-1, -2], keepdim=keepdim)


    def forward(self, x):
        q, k, v = self.transform(x)
        att_energy = self.dist(q.unsqueeze(1), k.unsqueeze(2))
        # att_prob = nn.Softmax(dim=-2)(1 / (1 + torch.log(1 + att_energy))).transpose(-1, -2) # attention matrix
        att_prob = nn.Softmax(dim=-2)(-self.alpha.exp() * att_energy - self.beta).transpose(-1, -2)
        return self.cal_w_mean(att_prob, v) # aggregation + bias + nonlinear


class GyroSPDAttention(SPDOperator):
    def __init__(self, n, metric="LEM", power=1.0, device="cuda", dtype=torch.float):
        super().__init__()
        self.n, self.metric = n, metric
        self.device, self.dtype = device, dtype
        self.power=torch.tensor(power)
        self.q_morphism = nn.Parameter(torch.randn((n, n), dtype=torch.double) * 2 - 1.0)
        self.k_morphism = nn.Parameter(torch.randn((n, n), dtype=torch.double) * 2 - 1.0)
        self.v_morphism = nn.Parameter(torch.randn((n, n), dtype=torch.double) * 2 - 1.0)
        self.v_bias = nn.Parameter((torch.randn((n, n), dtype=torch.double) * 2 - 1.0) * 1e-3)

        c1, n1, n2 = 1, 15, 4
        dim2 = n2 * (n2 + 1) // 2


        self.alpha = nn.Parameter((torch.tensor(1).to(self.device, self.dtype)), requires_grad=True)
        self.beta = nn.Parameter((torch.tensor(1).to(self.device, self.dtype)), requires_grad=True)
        if metric == "AIM":
            self.transform = self.transform_aim
            self.dist = self.dist_aim
            self.fuse = self.fuse_aim
        elif metric == "LEM":
            self.transform = self.transform_lem
            self.dist = self.dist_lem
            self.fuse = self.fuse_lem
        elif metric == "LCM":
            self.transform = self.transform_lcm
            self.dist = self.dist_lcm
            self.fuse = self.fuse_lcm
        else:
            raise NotImplementedError(f"Not implement metric {metric}.")

    @staticmethod
    def matrix2sym(x):
        return 0.5 * (x + x.transpose(-1, -2))

    @staticmethod
    def morphism(x: torch.Tensor, y: torch.Tensor) -> torch:
        orth_mat = cayley_map(matrix2skew(x))
        return orth_mat @ y @ orth_mat.transpose(-1, -2)

    @staticmethod
    def chol_log(x: torch.Tensor) -> torch.Tensor:
        chol_x = torch.linalg.cholesky(x)
        diag = chol_x.diagonal(dim1=-2, dim2=-1).log()
        return chol_x.tril(-1) + chol_x.tril(-1).transpose(-1, -2) + diag.diag_embed()

    @staticmethod
    def chol_log_inv(x: torch.Tensor) -> torch.Tensor:
        l = x.tril(-1) + x.diagonal(dim1=-2, dim2=-1).exp().diag_embed()
        return l @ l.transpose(-1, -2)

    def cal_w_mean(self, W, x):
        W = W.double().unsqueeze(-1).unsqueeze(-1)
        mean = x.unsqueeze(2) * W
        return mean.sum(dim=1)

    def left_add_tan_aim(self, x, y, is_inverse: bool = False):
        """
        left gyro translation when x is sym
        """
        x = -x if is_inverse else x
        x = self.expm_sqrt(x)
        return x @ y @ x

    def transform_base(self, x):

        q = self.morphism(self.q_morphism, x)
        k = self.morphism(self.k_morphism, x)
        v = self.morphism(self.v_morphism, x)
        return q, k, v

    def transform_aim(self, x):
        return self.transform_base(x)

    def v2V(self, v):
        # Separate the diagonal and lower triangular parts
        dim=v.shape[-1]
        n = int((-1 + math.sqrt(1 + 8 * dim)) / 2)
        diag_part = v[..., :n]  # First n elements are the diagonal
        tril_part = v[..., n:]  # The rest are the lower triangular part (excluding diagonal)

        # Create an empty tensor to store the symmetric matrix
        V_new = torch.zeros(*v.shape[:-1], n, n, dtype=v.dtype, device=v.device)

        # Assign the diagonal elements
        diag_indices = torch.arange(n)
        diag_values = diag_part
        V_new[..., diag_indices, diag_indices] = diag_values

        # Indices for the lower triangular part
        tril_indices = torch.tril_indices(n, n, offset=-1)

        # Assign the off-diagonal elements from the tril_part
        V_new[..., tril_indices[0], tril_indices[1]] = tril_part / (2 ** 0.5)

        return V_new + V_new.tril(-1).transpose(-2, -1)

    def rieg_mlr(self, S, Z, gamma):
        X_new = inner_product(S - self.matrix2sym(Z), self.matrix2sym(gamma))
        # X_new = inner_product(S, Z) - gamma.squeeze(-1, -2).mul(inner_product(Z, Z).sqrt())
        return X_new.sum(-1)

    def SPD3DConv(self, S, Z, gamma,is_phi_inv=True):
        v = self.rieg_mlr(S, Z.unsqueeze(0), gamma.unsqueeze(0))
        V = self.v2V(v)
        return V

    def transform_base_fc(self, x):
        x = x.unsqueeze(2).unsqueeze(2)
        q = self.SPD3DConv(x, self.q_fc_z, self.q_fc_g)
        k = self.SPD3DConv(x, self.k_fc_z, self.k_fc_g)
        v = self.SPD3DConv(x, self.v_fc_z, self.v_fc_g)
        return q, k, v

    def transform_lem(self, x):
        # x = self.logm(x)
        return self.transform_base(self.logm(x))

    def transform_lcm(self, x):
        return self.transform_base(self.chol_log(x))


    @staticmethod
    def dist_lem(a: torch.Tensor, b: torch.Tensor, keepdim=False) -> torch.Tensor:
        return torch.norm(a - b, dim=[-1, -2], keepdim=keepdim)

    @staticmethod
    def dist_lcm(a: torch.Tensor, b: torch.Tensor, keepdim=False) -> torch.Tensor:
        return torch.norm(a.tril(0) - b.tril(0), dim=[-1, -2], keepdim=keepdim)

    def dist_aim(self, a: torch.Tensor, b: torch.Tensor, keepdim=False) -> torch.Tensor:
        a_sqrt = self.sqrtm(a)
        return 0.5 * torch.norm(self.logm(a_sqrt @ b @ a_sqrt), dim=[-1, -2], keepdim=keepdim)

    def fuse_lem(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x = self.cal_w_mean(weight, x)  # wfm bias power
        x = self.matrix2sym(self.v_bias) + x
        x = 1 / self.power * functional.sym_expm_power.apply(x, self.power)
        return x

    def fuse_aim(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x = self.expm(self.cal_w_mean(weight, self.logm(x)))
        x = self.left_add_tan_aim(self.matrix2sym(self.v_bias), x)  # bias
        x = 1 / self.power * self.powm(x, self.power)  # nonlinear
        return x

    def fuse_lcm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x = self.cal_w_mean(weight, x)  # wfm
        x = self.chol_log_inv(self.matrix2sym(self.v_bias) + x)
        x = 1 / self.power * self.powm(x, self.power)
        return x

    def forward(self, x):
        q, k, v = self.transform(x)
        att_energy = self.dist(q.unsqueeze(1), k.unsqueeze(2))
        att_prob = nn.Softmax(dim=-2)(1 / (1 + torch.log(1 + att_energy))).transpose(-1, -2) # attention matrix
        # att_prob = nn.Softmax(dim=-2)(-self.alpha.exp() * att_energy - self.beta).transpose(-1, -2)
        return self.fuse(v, att_prob) # aggregation + bias + nonlinear



class GyroAttention(nn.Module):
    def __init__(self, n:int, p:int, manifold='PSPD', spd_metric=None, activation_power=None):
        super().__init__()
        self.n = n
        self.device = torch.device('cuda')
        self.dtype = torch.double
        if manifold == 'SPD':
            self.SPD = GyroSPDAttention(n, spd_metric)
            self.forward = self.SPD.forward
        elif manifold == 'Gr':
            self.p = p
            self.Gr = GyroGrAttention(n, p)
            self.forward = self.Gr.forward
        elif manifold == 'PSPD':
            self.p = p
            self.Gr = GyroGrAttention(n, p)
            self.SPD = GyroSPDAttention(p, spd_metric)
            self.forward = self.forward_pspd

        self.alpha = nn.Parameter((torch.tensor(1).to(self.device, self.dtype)), requires_grad=True)
        self.beta = nn.Parameter((torch.tensor(0).to(self.device, self.dtype)), requires_grad=True)

    def forward_pspd(self, x_gr, x_spd):
        q_gr, k_gr, v_gr = self.Gr.transform(x_gr)
        q_spd, k_spd, v_spd = self.SPD.transform(x_spd)
        att_energy_gr = self.Gr.dist(q_gr.unsqueeze(1), k_gr.unsqueeze(2))
        att_energy_spd = self.SPD.dist(q_spd.unsqueeze(1), k_spd.unsqueeze(2))

        # attention probability
        att_energy = att_energy_spd + att_energy_gr
        att_prob = nn.Softmax(dim=-2)(1 / (1 + torch.log(1 + att_energy))).transpose(-1, -2)
        # att_prob = nn.Softmax(dim=-2)(-self.alpha * (att_energy + self.beta)).transpose(-1, -2)
        return self.Gr.fuse(v_gr, att_prob), self.SPD.fuse(v_spd, att_prob)

# --------- merged model blocks ---------
class PowLog(nn.Module):
    def __init__(self, power):
        super().__init__()
        self.power = torch.tensor(power)

    def forward(self, x):
        x = functional.sym_powm.apply(x, self.power)
        return 1 / self.power * x


class LogEig(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        return functional.sym_logm.apply(X)



def patch_len(n, epochs):
    base = n // epochs
    remainder = n % epochs
    list_len = [base + 1 if i < remainder else base for i in range(epochs)]
    return list_len


class Signal2Spd(nn.Module):
    # convert signal epoch to SPD matrix
    def __init__(self, power=1.0, device='cuda', tr_norm=False):
        super().__init__()
        self.device = device
        self.power = torch.tensor(power, device=self.device)
        self.tr_norm = tr_norm

    def forward(self, x):
        x = x.squeeze()
        x = x - x.mean(dim=-1,keepdim=True)
        cov = x @ x.transpose(-1, -2) / (x.shape[-1] - 1)
        if self.tr_norm:
            cov /= cov.diagonal(offset=0, dim1=-1, dim2=-2).sum(-1, keepdim=True).unsqueeze(-1)
        return cov + (1e-5 * torch.eye(cov.shape[-1], device=x.device))


class E2R(nn.Module):
    def __init__(self, epochs, power=1.0, device='cuda', dim=-1):
        super().__init__()
        self.epochs = epochs
        self.device = device
        self.power = power
        self.signal2spd = Signal2Spd()
        self.dim = dim

    def forward(self, x):
        list_patch = patch_len(x.shape[self.dim], self.epochs)
        x = torch.stack([self.signal2spd(p) for p in torch.split(x, list_patch, dim=self.dim)])
        return x.unsqueeze(1).permute(1, 0, 2, 3) if x.ndim == 3 else x.permute(1, 0, 2, 3)


class MultiHeadSelfAttention(nn.Module):
    dim_in: int  # input dimension
    dim_k: int  # key and query dimension
    dim_v: int  # value dimension
    num_heads: int  # number of heads, for each head, dim_* = dim_* // num_heads

    def __init__(self, dim_in, dim_k, dim_v, num_heads=2):
        super(MultiHeadSelfAttention, self).__init__()
        # assert dim_k % num_heads == 0 and dim_v % num_heads == 0, "dim_k and dim_v must be multiple of num_heads"
        self.dim_in = dim_in
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.num_heads = num_heads
        self.linear_q = nn.Linear(dim_in, dim_k, bias=False)
        self.linear_k = nn.Linear(dim_in, dim_k, bias=False)
        self.linear_v = nn.Linear(dim_in, dim_v, bias=False)
        self._norm_fact = 1 / sqrt(dim_k // num_heads)

    def forward(self, x):
        # x: tensor of shape (batch, n, dim_in)
        x = x.squeeze()
        if len(x.shape) == 2:
            x = x.unsqueeze(0)
        batch, n, dim_in = x.shape
        assert dim_in == self.dim_in

        nh = self.num_heads
        dk = self.dim_k // nh  # dim_k of each head
        dv = self.dim_v // nh  # dim_v of each head

        q = self.linear_q(x).reshape(batch, n, nh, dk).transpose(1, 2)  # (batch, nh, n, dk)
        k = self.linear_k(x).reshape(batch, n, nh, dk).transpose(1, 2)  # (batch, nh, n, dk)
        v = self.linear_v(x).reshape(batch, n, nh, dv).transpose(1, 2)  # (batch, nh, n, dv)

        dist = torch.matmul(q, k.transpose(2, 3)) * self._norm_fact  # batch, nh, n, n
        dist = torch.softmax(dist, dim=-1)  # batch, nh, n, n

        att = torch.matmul(dist, v)  # batch, nh, n, dv
        att = att.transpose(1, 2).reshape(batch, n, self.dim_v)  # batch, n, dim_v
        return att


class TrilEmbed(nn.Module):
    def __init__(self, ndim, tril=False):
        super().__init__()

        self.tril = tril
        if self.tril:
            ixs_lower = torch.tril_indices(ndim, ndim, offset=-1)
            ixs_diag = torch.arange(start=0, end=ndim, dtype=torch.long)
            self.ixs = torch.cat((ixs_diag[None, :].tile((2, 1)), ixs_lower), dim=1)
        else:
            self.ixs = torch.tril_indices(ndim, ndim, offset=-1)  # 只取下三角部分
        self.ndim = ndim

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.embed(X)

    def embed(self, X: torch.Tensor) -> torch.Tensor:

        return X[..., self.ixs[0], self.ixs[1]]




class GyroPSPDAttBCI(nn.Module):
    def __init__(self, args:Any):
        super().__init__()
        dim1 = 22

        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, dim1, (22, 1)), nn.BatchNorm2d(dim1), nn.ELU())

        self.conv_block2 = nn.Sequential(
            nn.Conv2d(dim1, dim1, (1, 13), bias=False, groups=dim1, padding=(0, 12 // 2)),
            nn.Conv2d(dim1, dim1, (1, 1), bias=False, padding=(0, 0)),
            nn.BatchNorm2d(dim1),
            nn.ELU(),
            nn.Conv2d(dim1, args.in_size, (1, 12), padding=(0, 6)),
            nn.BatchNorm2d(args.in_size),
            nn.ELU())

        self.E2R = E2R(args.epochs)
        self.pspd = PSPDComposition(args.in_size, args.p)
        self.att = GyroAttention(args.in_size, args.p,
                                             spd_metric=args.spd_metric,
                                             activation_power=args.activation_power)


        cls_gr = nn.Sequential(
            ProjMap(),
            TrilEmbed(args.in_size, True),
            nn.Linear(args.epochs * args.in_size * args.in_size, 4, bias=True,)
        )

        self.proj = ProjMap()
        self.linear_pow = PowLog(args.power)
        self.flat = nn.Flatten()
        self.linear_gr = nn.Linear(args.epochs * args.in_size * args.in_size, 4, bias=True, dtype=torch.double)
        self.linear_spd = nn.Linear(args.epochs * args.p * args.p, 4, bias=True, dtype=torch.double)
        self.linear = nn.Linear(args.epochs * args.p * args.p + args.epochs * args.in_size * args.in_size, 4, bias=True,
                                dtype=torch.double)
        self.w = args.linear_weight

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.E2R(x.double())

        x_gr, x_spd = self.pspd(x)
        x_gr, x_spd = self.att(x_gr, x_spd)

        x_gr = self.proj(x_gr)
        x_gr = self.flat(x_gr)

        x_spd = self.linear_pow(x_spd)
        x_spd = self.flat(x_spd)

        # x_gr = self.linear_gr(x_gr)
        # x_spd = self.linear_spd(x_spd)
        x = torch.cat([x_gr, x_spd], dim=1)
        x = self.linear(x)
        # x = x_gr + self.w * x_spd
        return x


class SymAttBCI(nn.Module):
    def __init__(self, args: Any):
        super().__init__()
        self.device='cuda'
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 20, (22, 1)).to(self.device),
            nn.BatchNorm2d(20).to(self.device),
            nn.Conv2d(20, 15, (1, 72), padding=(0, 36)).to(self.device),
            nn.BatchNorm2d(15).to(self.device),
        )

        self.E2R = E2R(4)
        self.att1 = SymSPDAttention(d_in=15, d_out=6).to(self.device)

        self.cls_spd = nn.Sequential(
            TrilEmbed(6, True),
            nn.Flatten(),
            nn.Linear(int(4 * 6 * (6 + 1) // 2), 5, bias=True),
            )


    def forward(self, x):
        x = self.cnn(x.to('cuda'))
        x = self.E2R(x)
        x_spd = self.att1(x)
        x_spd = self.cls_spd(x_spd.to('cpu'))
        return x_spd





class SymAttMamem(nn.Module):
    def __init__(self, args: Any):
        super().__init__()
        self.device='cuda'
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 20, (8, 1)),
            nn.BatchNorm2d(20),
            nn.Conv2d(20, args.in_size, (1, 72), padding=(0, 36)),
            nn.BatchNorm2d(args.in_size),
        ).to(self.device)

        self.E2R = E2R(6)
        self.att1 = SymSPDAttention(d_in=15, d_out=4,)

        self.cls_spd = nn.Sequential(
            TrilEmbed(args.p, True),
            nn.Flatten(),
            # nn.Dropout(0.2),
            nn.Linear(int(6 * 4 * (4 + 1) // 2), 5, bias=True),
            )


    def forward(self, x):
        x = self.cnn(x.to('cuda'))
        x = self.E2R(x)
        x_spd = self.att1(x)
        x_spd = self.cls_spd(x_spd.to(torch.float))
        return x_spd









class GyroAttMamem(nn.Module):
    def __init__(self, args: Any):
        super().__init__()
        dim1 = 20

        self.conv_block = nn.Sequential(
            nn.Conv2d(1, dim1, (8, 1)),
            nn.BatchNorm2d(dim1), nn.ELU(),
            nn.Conv2d(dim1, dim1, (1, 36), bias=False, groups=dim1, padding=(0, 36//2)),
            nn.Conv2d(dim1, dim1, (1, 1), bias=False, padding=(0, 0)),
            nn.BatchNorm2d(dim1), nn.ELU(),
            nn.Conv2d(dim1, args.in_size, (1, 72), padding=(0, 36)),
            nn.BatchNorm2d(args.in_size), nn.ELU()
            )

        self.device='cuda'

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 20, (8, 1)),
            nn.BatchNorm2d(20),
            nn.Conv2d(20, args.in_size, (1, 72), padding=(0, 36)),
            nn.BatchNorm2d(args.in_size),
        ).to(self.device)

        self.E2R = E2R(args.epochs)
        self.pspd = PSPDComposition(args.in_size, args.p).to('cpu')
        self.att1 = GyroAttention(args.in_size, args.p, manifold='PSPD',
                                              spd_metric=args.spd_metric,
                                              activation_power=args.activation_power*args.power)

        self.cls_gr = nn.Sequential(
            ProjMap(),
            TrilEmbed(args.in_size, True),
            nn.Flatten(),
            # nn.Dropout(0.2),
            nn.Linear(int(args.epochs * args.in_size * (args.in_size + 1) // 2), 5, bias=True,)
        )

        self.cls_spd = nn.Sequential(
            TrilEmbed(args.p, True),
            nn.Flatten(),
            # nn.Dropout(0.2),
            nn.Linear(int(args.epochs * args.p * (args.p + 1) // 2), 5, bias=False, ),
            )


        self.w = args.linear_weight
        self.condition1 = []
        self.condition2 = []

    def forward(self, x):
        x = self.conv_block(x.to('cuda'))
        # x = self.cnn(x.to('cuda'))
        x = self.E2R(x)
        x_gr, x_spd = self.pspd(x.to(torch.double))
        x_gr, x_spd = self.att1(x_gr, x_spd)
        x_gr = self.cls_gr(x_gr.to(torch.float))

        # x_spd = self.att1(x.to(torch.float))
        x_spd = self.cls_spd(x_spd.to(torch.float))

        x = x_gr + self.w * x_spd
        # x = x_spd
        return x


class GyroAttBCICha(nn.Module):
    def __init__(self, args: Any):
        super().__init__()
        dim1 = 22
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, dim1, (56, 1)), nn.BatchNorm2d(dim1), nn.ELU())

        self.conv_block2 = nn.Sequential(
            # nn.Dropout(p=args.drop_out),
            nn.Conv2d(dim1, dim1, (1, 17), bias=False, groups=dim1, padding=(0, 16 // 2)),
            nn.Conv2d(dim1, dim1, (1, 1), bias=False, padding=(0, 0)),
            nn.BatchNorm2d(dim1),
            nn.ELU(),
            nn.Conv2d(dim1, args.in_size, (1, 64), padding=(0, 32)),
            nn.BatchNorm2d(args.in_size),
            nn.ELU())

        self.conv_block3 = nn.Sequential(
            # nn.Dropout(p=args.drop_out),
            nn.Conv2d(dim1, dim1, (1, 17), bias=False, groups=dim1, padding=(0, 16 // 2)),
            nn.Conv2d(dim1, dim1, (1, 1), bias=False, padding=(0, 0)),
            nn.BatchNorm2d(dim1),
            nn.ELU(),
            nn.Conv2d(dim1, args.in_size, (1, 64), padding=(0, 32)),
            nn.BatchNorm2d(args.in_size),
            nn.ELU())

        self.conv_block4 = nn.Sequential(
            # nn.Dropout(p=args.drop_out),
            nn.Conv2d(dim1, dim1, (1, 17), bias=False, groups=dim1, padding=(0, 16 // 2)),
            nn.Conv2d(dim1, dim1, (1, 1), bias=False, padding=(0, 0)),
            nn.BatchNorm2d(dim1),
            nn.ELU(),
            nn.Conv2d(dim1, args.in_size, (1, 64), padding=(0, 32)),
            nn.BatchNorm2d(args.in_size),
            nn.ELU())

        self.E2R = E2R(args.epochs)
        # self.E2R = E2RChannel(args.epochs)
        self.pspd = PSPDComposition(args.in_size, args.p)
        self.att = GyroAttention(args.in_size, args.p,
                                             spd_metric=args.spd_metric,
                                             activation_power=args.activation_power)

        self.proj = ProjMap()
        self.linear_pow = PowLog(args.power)
        self.flat = nn.Flatten()
        self.linear_gr = nn.Linear(args.epochs * args.in_size * args.in_size, 2, bias=True, dtype=torch.double)
        self.linear_spd = nn.Linear(args.epochs * args.p * args.p, 2, bias=True, dtype=torch.double)
        self.w = args.linear_weight
        self.condition1 = []
        self.condition2 = []
    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        # x2 = self.conv_block3(x)
        # x3 = self.conv_block4(x)
        # x = torch.cat([x1, x2, x3], dim=1)
        x = self.E2R(x.double())
        # x = self.bimap(x)
        x_gr, x_spd = self.pspd(x)
        x_gr, x_spd = self.att(x_gr,x_spd)

        x_gr = self.proj(x_gr)
        x_gr = self.flat(x_gr)

        x_spd = self.linear_pow(x_spd)
        x_spd = self.flat(x_spd)

        x_gr = self.linear_gr(x_gr)
        x_spd = self.linear_spd(x_spd)

        x = x_gr# + self.w * x_spd
        return x
