import numpy as np
from pymoo.core.problem import Problem
from pymoo.util.reference_direction import get_partition_closest_to_points as pcp
from pymoo.util.ref_dirs import get_reference_directions as grd
from pymoo.problems.many.dtlz import generic_sphere
import pickle


def sphere0(x):
    return np.sum(x ** 2, axis=1)


def elliptical(x, a=6.):  # cond: condition
    return np.sum(10 ** (a * np.arange(x.shape[1]) / (x.shape[1] - 1.)) * x ** 2, axis=1)


def schwefel0(x):
    return np.sum(np.cumsum(x, axis=1) ** 2, axis=1)


def rosenbrock0(x, b=0., cd=1e6):
    x = x + b
    # return np.sum(100. * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (x[:, :-1] - 1.) ** 2, axis=1)
    return np.sum(cd * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (x[:, :-1] - 1.) ** 2, axis=1)


def discus(x):
    return 1e6 * x[:, 0] ** 2 + np.sum(x[:, 1:] ** 2, axis=1)


def cigar(x):
    return x[:, 0] ** 2 + 1e6 * np.sum(x[:, 1:] ** 2, axis=1)


def cigar_tablet(x):
    return 1e6 * x[:, 0] ** 2 + 1e3 * np.sum(x[:, 1:-1] ** 2, axis=1) + x[:, -1] ** 2


def two_axes(x):
    return 1e6 * np.sum(x[:, :len(x[0]) // 2] ** 2, axis=1) + np.sum(x[:, len(x[0]) // 2:] ** 2, axis=1)


def dif_pow(x):
    return np.sum(np.abs(x) ** (2. + 4. * np.arange(len(x[0])) / (len(x[0]) - 1.)), axis=1)


def pf_sphere_tri(n_points):
    ref_dirs = grd("uniform", n_dim=3, n_partitions=pcp(n_points, 3))
    return generic_sphere(ref_dirs)


def f3_sphere(x):
    pix = .5 * np.pi * x[:, :2]
    sin1, cos1, sin2, cos2 = np.sin(pix[:, 0]), np.cos(pix[:, 0]), np.sin(pix[:, 1]), np.cos(pix[:, 1])
    return [cos1 * cos2, cos1 * sin2, sin1]


class UF(Problem):
    def __init__(self, D, M, seed=1):
        self.zl, self.zu = np.zeros(M, float), np.ones(M, float)
        self._idx = [np.arange(start=i + M, stop=D + 1, step=M) - 1
                     for i in range(M)] if M > 2 else [np.arange(3, D + 1, 2), np.arange(2, D + 1, 2)]
        super().__init__(n_var=D, n_obj=M, n_ieq_constr=0, xl=np.zeros(D, float), xu=np.ones(D, float))

        np.random.seed(seed)
        self._rot = np.linalg.qr(np.random.randn(D - M + 1, D - M + 1))[0]
        while np.linalg.matrix_rank(self._rot) < D - M + 1:
            self._rot = np.linalg.qr(np.random.randn(D - M + 1, D - M + 1))[0]
        self.D, self.M = D, M

    def _calc_pareto_front(self, n_pareto_points=100):
        raise NotImplementedError

    def _kernel(self, x):  # the difficulty of optimization
        return elliptical(x, 2.)  # sphere0(x)  # schwefel0(x)  # raise NotImplementedError  #

    def _pf(self, x):
        raise NotImplementedError

    def _ps(self, x):  # the shape of the ps
        raise NotImplementedError

    def _evaluate(self, x, out, *args, **kwargs):
        d = (x[:, self.n_obj - 1:] - self._ps(x)).dot(self._rot)
        out['F'] = np.vstack([f + self._g(d, i) for i, f in enumerate(self._pf(x))]).T

    def _g(self, d, i):
        return 2. / len(self._idx[i]) * self._kernel(d[:, self._idx[i] - self.n_obj])

    def ps(self, n_points=100):
        raise NotImplementedError


class UFBi(UF):
    def __init__(self, D, M=2):
        super().__init__(D, M)
        self.xl[M-1:], self.xu[M-1:] = -1., 1.

    def _calc_pareto_front(self, n_pareto_points=100):  # default implementation is sphere (i.e., UF8)
        f0 = np.linspace(0., 1., n_pareto_points, True)
        return np.vstack((f0, 1. - np.sqrt(f0))).T

    def _pf(self, x):  # default implementation is sphere (i.e., UF8)
        return x[:, 0], 1. - np.sqrt(x[:, 0])

    def _ps(self, x):  # the shape of the ps, default implementation is UF8
        raise NotImplementedError

    def ps(self, n_points=100):
        x = np.zeros((n_points, self.n_var), float)
        x[:, 0] = np.linspace(0., 1., n_points, True)
        x[:, self.n_obj - 1:] = self._ps(x)  # .dot(np.linalg.inv(self._rot))
        return x

    def _get2n(self):
        return np.arange(self.n_obj, self.n_var + 1)

    @staticmethod
    def _x1t(x):
        return np.transpose([x[:, 0]])

    def _six_pi_x_plus_i_pi_over_n(self, x, idx=None):
        return np.pi * (6. * self._x1t(x) + (self._get2n() if idx is None else idx) / self.n_var)

    @staticmethod
    def _tri(tri, y, scale=1.):
        return tri(scale * y)

    def _merge(self, odd, even):
        y = np.zeros((len(odd), self.n_var - self.n_obj + 1), float)
        y[:, self._idx[0] - self.n_obj - 1] = odd
        y[:, self._idx[1] - self.n_obj - 1] = even
        return y


class UFTri(UF):  # TODO: extend to many-obj
    def __init__(self, D, M=3):
        super().__init__(D, M)
        self.xl[M-1:], self.xu[M-1:] = -2., 2.

    def _calc_pareto_front(self, n_pareto_points=100):  # default implementation is sphere (i.e., UF8)
        return pf_sphere_tri(n_pareto_points)

    def _pf(self, x):  # default implementation is sphere (i.e., UF8)
        return f3_sphere(x)

    def _ps(self, x):
        raise NotImplementedError

    def ps(self, n_points=100):
        n = round(np.sqrt(n_points))
        x = np.zeros((n * n, self.n_var), float)
        X, Y = np.meshgrid(np.linspace(0., 1., n, True), np.linspace(0., 1., n, True))
        x[:, :2] = np.vstack([X.ravel(), Y.ravel()]).T
        x[:, self.n_obj - 1:] = self._ps(x)  # .dot(np.linalg.inv(self._rot))
        return x

    def _get_x1_x2_theta_j(self, x):
        x1, x2 = np.transpose([x[:, 0]]), np.transpose([x[:, 1]])
        j = 2. * np.pi / self.n_var * (np.arange(self.n_obj, self.n_var + 1) - self.n_obj)
        return x1, x2, j


class P1(UFBi):
    def __init__(self, D=30):
        UFBi.__init__(self, D)

    def _ps(self, x):
        return self._merge(np.cos(self._six_pi_x_plus_i_pi_over_n(x, self._idx[0])),
                           np.sin(self._six_pi_x_plus_i_pi_over_n(x, self._idx[1]))) * self._x1t(x) * .8


class P2(UFBi):
    def __init__(self, D=30):
        UFBi.__init__(self, D)

    def _ps(self, x):
        return self._merge(np.cos(self._six_pi_x_plus_i_pi_over_n(x, self._idx[0]) / 3),
                           np.sin(self._six_pi_x_plus_i_pi_over_n(x, self._idx[1]))) * self._x1t(x) * .8


class P3(UFBi):
    def __init__(self, D=30):
        UFBi.__init__(self, D)

    def _ps(self, x):
        pix_1 = self._six_pi_x_plus_i_pi_over_n(x, self._idx[0])
        pix_2 = self._six_pi_x_plus_i_pi_over_n(x, self._idx[1])
        x1t = self._x1t(x)
        return self._merge(.3 * (x1t * np.cos(4. * pix_1) + 2.) * np.cos(pix_1),
                           .3 * (x1t * np.cos(4. * pix_2) + 2.) * np.sin(pix_2)) * self._x1t(x)


class P4(UFBi):
    def __init__(self, D=30):
        UFBi.__init__(self, D)

    def _ps(self, x):
        return np.sin(self._six_pi_x_plus_i_pi_over_n(x))


class P5(UFTri):
    def __init__(self, D=30):
        UFTri.__init__(self, D)

    def _ps(self, x):  # the shape of the ps, default implementation is UF8
        x1, x2 = np.transpose([x[:, 0]]), np.transpose([x[:, 1]])
        return x2 * np.sin(np.pi * (2 * x1 + np.arange(self.n_obj, self.n_var + 1) / self.n_var))


class P6(UFTri):
    def __init__(self, D=30):
        UFTri.__init__(self, D)

    def _ps(self, x):
        x1, x2, j = self._get_x1_x2_theta_j(x)
        return (x1 + x2) * np.cos(4. * np.pi / self.n_obj * (x1 + x2) + j)  # / self.n_obj / 2.


class P7(UFTri):
    def __init__(self, D=30):
        UFTri.__init__(self, D)

    def _ps(self, x):
        x1, x2, j = self._get_x1_x2_theta_j(x)
        return np.sin(2. * np.pi * x1 - 1. + j) ** 3. + np.sin(2. * np.pi * x2 - 1. + j) ** 3.


class P8(UFTri):
    def __init__(self, D=30):
        UFTri.__init__(self, D)

    def _ps(self, x):
        x1, x2, j = self._get_x1_x2_theta_j(x)
        return x1 ** 2. * np.sin(4.5 * np.pi * x1 + j) + x2 ** 2. * np.sin(4.5 * np.pi * x2 + j)  # / 2. + 1.


class P9(UFTri):
    def __init__(self, D=30):
        UFTri.__init__(self, D)

    def _ps(self, x):
        x1, x2, j = self._get_x1_x2_theta_j(x)
        x12m, e_1 = (x1 + x2) / 2., np.exp(-1.)
        return (x12m + np.exp(np.sin(7 * np.pi * x12m - np.pi / 2. + j)) - e_1) / (1. + np.exp(1.) + e_1) * 4. - 2.


class P10(UFTri):
    def __init__(self, D=30):
        UFTri.__init__(self, D)

    def _ps(self, x):
        x1, x2, j = self._get_x1_x2_theta_j(x)
        return (x1 + x2) - (np.abs(np.sin(2.5 * np.pi * x1 - np.pi / 2. + j)) -
                            np.abs(np.sin(2.5 * np.pi * x2 - np.pi / 2. + j))) / 2. - .5


class P11(UFBi):
    def __init__(self, D=30):
        UFBi.__init__(self, D)

    def _ps(self, x):
        return 2. * self._x1t(x) ** (.5 + 1.5 * np.arange(self.n_var - 1) / (self.n_var - 2.)) - 1.

    def _kernel(self, x):
        return elliptical(x, 6.)  # rosenbrock0(x, 1.)  #


class P12(P11):
    def __init__(self, D=30):
        super().__init__(D)

    def _kernel(self, x):
        return rosenbrock0(x, 1.)


class P13(P11):
    def __init__(self, D=30):
        super().__init__(D)

    def _kernel(self, x):
        return cigar(x)  #


class P14(P11):
    def __init__(self, D=30):
        super().__init__(D)

    def _kernel(self, x):
        return discus(x)  #


class P15(P11):
    def __init__(self, D=30):
        super().__init__(D)

    def _kernel(self, x):
        return cigar_tablet(x)  # dif_pow(x)


class P16(P11):
    def __init__(self, D=30):
        super().__init__(D)

    def _kernel(self, x):
        return two_axes(x)  # dif_pow(x)


class P17(UFTri):
    def __init__(self, D=30):
        UFTri.__init__(self, D)

    def _ps(self, x):
        x1, x2 = np.transpose([x[:, 0]]), np.transpose([x[:, 1]])
        return x2 * (2. * np.sqrt(1. - x1 ** 2.) - 1.)
        # return x2 ** 2. * (4. * np.sqrt(1. - x1 ** 2.) - 2.) + (1. - x2 ** 2.) * (4. * np.sqrt(x1 * (2. - x1)) - 2.)

    def _kernel(self, x):
        return elliptical(x, 6.)


class P18(P17):
    def __init__(self, D=30):
        super().__init__(D)

    def _kernel(self, x):
        return rosenbrock0(x, 1.)


class P19(P17):
    def __init__(self, D=30):
        super().__init__(D)

    def _kernel(self, x):
        return cigar(x)  #


class P20(P17):
    def __init__(self, D=30):
        super().__init__(D)

    def _kernel(self, x):
        return discus(x)  #


class P23(P1):
    def __init__(self, D=30, cd=1):
        super().__init__(D)
        self._cd = cd

    def _kernel(self, x):
        return elliptical(x, self._cd)

    def name(self):
        return 'P1_' + str(self._cd)


class P24(P2):
    def __init__(self, D=30, cd=1):
        super().__init__(D)
        self._cd = cd

    def _kernel(self, x):
        return elliptical(x, self._cd)

    def name(self):
        return 'P2_' + str(self._cd)


class P25(P3):
    def __init__(self, D=30, cd=1):
        super().__init__(D)
        self._cd = cd

    def _kernel(self, x):
        return elliptical(x, self._cd)

    def name(self):
        return 'P3_' + str(self._cd)


class P26(P4):
    def __init__(self, D=30, cd=1):
        super().__init__(D)
        self._cd = cd

    def _kernel(self, x):
        return elliptical(x, self._cd)

    def name(self):
        return 'P3_' + str(self._cd)


class P27(P1):
    def __init__(self, D=30, cd=2):
        super().__init__(D)
        self._cd = cd

    def _kernel(self, x):
        return rosenbrock0(x, 1., 10. ** self._cd)


class HoneyComb(Problem):
    def __init__(self):
        xl = np.array([20, 6, 20, 0, 8000], float)
        xu = np.array([60, 15, 40, 30, 25000], float)
        self.zu = np.array([-180., 2.])
        self.zl = np.array([-306., -.24])  # np.array([-400., 2.])
        super(HoneyComb, self).__init__(n_var=5, n_obj=2, xl=xl, xu=xu)
        self.D, self.M = 5, 2

        self._H1 = 1e-5 * np.array([[0, -2320, 1220, -795, -2.0755],
                                    [-2320, 0, -5555, 0, 0],
                                    [1220, -5555, 0, 0, 2.0605],
                                    [-795, 0, 0, 0, -2.096],
                                    [-2.0755, 0, 2.0605, -2.096, 0]])
        self._u1 = np.array([-.3, .096, 1.124, .968, -4.148 * 1e-3])

        self._H2 = 1e-7 * np.array([[6777, 0, -4425.5, 4351, 0],
                                    [0, 0, 0, 768, -13.805],
                                    [-4425.5, 0, 0, -2200, 4.857],
                                    [4351, 768, -2200, 0, 0],
                                    [0, -13.805, 4.857, 0, 0]])
        self._u2 = np.array([-.0181, .042, 5.481 * 1e-3, -.0191, -3.416*1e-6])

        print(f'H1: eigv: {np.linalg.eig(self._H1)[0]}, cond: {np.linalg.cond(self._H1)}')
        print(f'H2: eigv: {np.linalg.eig(self._H2)[0]}, cond: {np.linalg.cond(self._H2)}')

    def _evaluate(self, x, out, *args, **kwargs):
        out['F'] = np.vstack([
            np.sum(x @ self._H1 * x, axis=1) + x.dot(self._u1) - 89.027,
            np.sum(x @ self._H2 * x, axis=1) + x.dot(self._u2) + .3753
        ]).T


class Milling(Problem):
    def __init__(self):
        xl = np.array([12.56, .02, 1, .5])
        xu = np.array([25.12, .06, 5, 2])
        self.zl = np.array([50., 0., -2000.])
        self.zu = np.array([100., 1., 0.])
        self.D, self.M = 4, 3
        super(Milling, self).__init__(n_var=4, n_obj=3, xl=xl, xu=xu)

        self._H1 = np.array([[0.066, -9.45, -0.1045, -0.3365],
                             [-9.45, 32117, 132.5, 604.5],
                             [-0.1045, 132.5, -16.98, 11.38],
                             [-0.3365, 604.5, 11.38, -47.6]])
        self._u1 = np.array([-1.18, -2429, 104.2, 129])

        self._H2 = np.array([[0.000355, -0.099, -0.0004775, -0.00328],
                             [-0.099, 35, 0.1045, 0.3915],
                             [-0.0004775, 0.1045, 0.00037, 0.011375],
                             [-0.00328, 0.3915, 0.011375, -0.0791]])
        self._u2 = np.array([-.0072, 1.89, -.0203, .3075])

        print(f'H1: eigv: {np.linalg.eig(self._H1)[0]}, cond: {np.linalg.cond(self._H1)}')
        print(f'H2: eigv: {np.linalg.eig(self._H2)[0]}, cond: {np.linalg.cond(self._H2)}')

    def _evaluate(self, x, out, *args, **kwargs):
        out['F'] = np.vstack([
            np.sum(x @ self._H1 * x, axis=1) + x.dot(self._u1) - 54.3,
            np.sum(x @ self._H2 * x, axis=1) + x.dot(self._u2) + .227,
            -400 / np.pi * np.prod(x, axis=1)
        ]).T
