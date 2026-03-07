import torch
import torch.nn as nn
from . import functional
from .functional import cayley_map, matrix2skew




class SPDOperator(nn.Module):
    def __init__(self):
        super(SPDOperator, self).__init__()

    @staticmethod
    def expm(x: torch.Tensor) -> torch.Tensor:
        return functional.sym_expm.apply(x)

    @staticmethod
    def logm(x: torch.Tensor) -> torch.Tensor:
        return functional.sym_logm.apply(x)

    @staticmethod
    def sqrtm(x: torch.Tensor) -> torch.Tensor:
        return functional.sym_sqrtm.apply(x)

    def powm(self, x: torch.Tensor, exponent) -> torch.Tensor:
        return functional.sym_powm.apply(x, exponent)

    @staticmethod
    def matrix2sym(x):
        return 0.5 * (x + x.transpose(-1, -2))

    @staticmethod
    def invsqrtm(x: torch.Tensor) -> torch.Tensor:
        return functional.sym_invsqrtm.apply(x)

    @staticmethod
    def expm_sqrt(x: torch.Tensor) -> torch.Tensor:
        return functional.sym_expm_sqrt.apply(x)


class SPDLEMGyro(SPDOperator):

    def __init__(self):
        super().__init__()

    def dist(self, a: torch.Tensor, b: torch.Tensor, keepdim=False) -> torch.Tensor:
        inner_term = self.logm(a) - self.logm(b)
        return torch.norm(inner_term, dim=[-1, -2], keepdim=keepdim)

    @staticmethod
    def morphism(x: torch.Tensor, y: torch.Tensor) -> torch:
        orth_mat = cayley_map(matrix2skew(x))
        return orth_mat @ y @ orth_mat.transpose(-1, -2)

    def left_addition_tangent(self, x, y, is_inverse: bool = False):
        """
        left gyro translation.
        formular: x ⊕ y = exp(x + log(y)), where x is sym.
        """
        x = -x if is_inverse else x
        return self.expm(x + self.logm(y))


class SPDLCMGyro(SPDOperator):

    def __init__(self):
        super().__init__()

    def diffeo(self, x: torch.Tensor) -> torch.Tensor:
        chol_x = torch.linalg.cholesky(x)
        diag = chol_x.diagonal(dim1=-2, dim2=-1).log()
        return chol_x.tril(-1) + chol_x.tril(-1).transpose(-1, -2) + diag

    def diffeo_inverse(self, x: torch.Tensor) -> torch.Tensor:
        l = x.tril(-1) + x.diagonal(dim1=-2, dim2=-1).exp().diag_embed()
        return l @ l.transpose(-1, -2)

    def left_addition_tangent(self, x, y, is_inverse: bool = False):
        """
        left gyro translation when x is sym
        """
        x = x.tril(0)
        return self.left_addition_spd(x, y, is_inverse)


    @staticmethod
    def left_addition_spd(x: torch.Tensor, y: torch.Tensor, is_inverse: bool = False):
        """
        left gyro translation.
        """
        chol_x = torch.linalg.cholesky(x)
        chol_y = torch.linalg.cholesky(y)
        diag_x = chol_x.diagonal(dim1=-2, dim2=-1)
        diag_y = chol_y.diagonal(dim1=-2, dim2=-1)
        if is_inverse:
            chol_x = -chol_x
            diag_x = diag_x.reciprocal()
        diag = diag_x * diag_y
        L = chol_x.tril(-1) + chol_y.tril(-1) + diag.diag_embed()
        return L @ L.transpose(-1, -2)


class SPDAIMGyro(SPDOperator):

    def __init__(self):
        super().__init__()

    def dist(self, x: torch.Tensor, y: torch.Tensor, keepdim=False):
        """
        d(x,y) = 0.5 *  ||log(x^{-1/2} @ y @ x^{-1/2})||_{F}
        """
        x_sqrt = self.sqrtm(x)
        return 0.5 * torch.norm(self.logm(x_sqrt @ y @ x_sqrt), dim=[-1, -2], keepdim=keepdim)

    @staticmethod
    def morphism(x: torch.Tensor, y: torch.Tensor) -> torch:
        orth_mat = cayley_map(matrix2skew(x))
        return orth_mat @ y @ orth_mat.transpose(-1, -2)

    def left_addition_tangent(self, x, y, is_inverse: bool = False):
        """
        left gyro translation when x is sym
        """
        x = -x if is_inverse else x
        x = self.expm_sqrt(x)
        return x @ y @ x

    def left_addition_spd(self, x: torch.Tensor, y: torch.Tensor, is_inverse: bool = False):
        """
        left gyro translation.
        formular: x ⊕ y = x^{1/2} @ y @ x^{1/2}
        """
        x = self.invsqrtm(x) if is_inverse else self.sqrtm(x)
        return x @ y @ x


if __name__ == '__main__':

    SPD = SPDOperator()
    def air_metric_inner_product(A, P, Q):
        """
        计算在点 A 的切空间上，切向量 P 和 Q 的仿射不变黎曼度量（AIRM）内积。
        """
        A_inv = torch.inverse(A)
        A_inv_P = torch.matmul(A_inv, P)
        A_inv_Q = torch.matmul(A_inv, Q)
        inner_product = torch.trace(torch.matmul(A_inv_P, A_inv_Q))
        return inner_product


    # 定义 SPD 矩阵 A 和 B
    A = torch.tensor([[1.0, 0], [0, 1]])
    B = torch.tensor([[3.0, 1.0], [1.0, 3.0]])
    print(torch.linalg.svdvals(B))
    # 定义切向量 P 和 Q
    P = torch.tensor([[-2.0, -1.0], [-1.0, -1.0]])
    Q = torch.tensor([[0.0, 3.0], [3.0, 0.0]])
    print(torch.linalg.matrix_exp(P))
    print(torch.linalg.matrix_exp(P))
    # 计算在 A 的切空间上的内积
    inner_product_A = air_metric_inner_product(A, P, Q)
    print(f"在 A 的切空间上，P 和 Q 的内积: {inner_product_A}")

    A_B_inv_sqrt = SPD.sqrtm(A @ torch.inverse(B))

    PT_A2B_P = A_B_inv_sqrt @ P @ A_B_inv_sqrt.t()
    PT_A2B_Q = A_B_inv_sqrt @ Q @ A_B_inv_sqrt.t()
    # 计算在 B 的切空间上的内积
    inner_product_B = air_metric_inner_product(B, PT_A2B_P, PT_A2B_Q)
    print(f"在 B 的切空间上，P 和 Q 的内积: {inner_product_B}")
