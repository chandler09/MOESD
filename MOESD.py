from pymoo.util.ref_dirs import get_reference_directions  # preferences
from pymoo.util.reference_direction import get_partition_closest_to_points
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
from pymoo.util.nds.fast_non_dominated_sort import fast_non_dominated_sort
from pymoo.operators.survival.rank_and_crowding.metrics import calc_crowding_distance
import numpy as np
from sklearn.metrics.pairwise import cosine_distances
from copy import deepcopy
import time
import warnings
from sklearn.metrics.pairwise import euclidean_distances
from CMA_ES import CMA
import heapq
from pymoo.decomposition.asf import ASF
from pymoo.decomposition.pbi import PBI
from util import p_gmm, fast_ln_mvn1, p_gmm_fast


warnings.filterwarnings('ignore')
pbi_theta = 5.
epsilon = 1e-50
# np.set_printoptions(precision=3, suppress=True)
alpha = 100.
a_mrr = .0


class GTuple:
    def __init__(self, m=None, covin=None, lndet=None):
        self.m = m.copy()
        self.covin = covin.copy()
        self.lndet = lndet


class Monitor:
    def __init__(self):
        self.reuse = 0
        self.update = 0
        self.replace = 0

    def reset(self):
        self.reuse, self.update, self.replace = 0, 0, 0


class MOESD:
    def __init__(self, problem,
                 g='TCH',
                 n_neighbor=20,  # None,
                 n_m2m=5,
                 pop_size=100,
                 light_log=True,
                 share=True,
                 jonas=True,
                 emira=True,
                 cfd=.01,  # 1 - confidence to reject null hypothesis
                 seed=1):
        self._cfd = cfd
        np.random.seed(seed)
        D, M = problem.n_var, problem.n_obj
        xl, xu = problem.xl, problem.xu
        self._verbose = False
        self._reuse = share
        self._replace = jonas
        self._ra = emira
        self.D, self._M, self._p = D, M, problem
        n_partitions = get_partition_closest_to_points(pop_size, problem.n_obj)
        self._w = get_reference_directions("uniform", n_dim=M, n_partitions=n_partitions)
        self._N = len(self._w)
        self._xl, self._xu = xl, xu
        self._hv = HV(ref_point=(1.1 * np.array(problem.zu)) if hasattr(problem, 'zu') else np.full(M, 10., float))

        self._igd = None
        if hasattr(problem, 'pareto_front'):
            pf = problem.pareto_front(500 if M == 2 else 990)
            if pf is not None:
                self._igd = IGD(pf)

        self._z = np.array(problem.zl) if hasattr(problem, 'zl') else np.full(M, np.inf, float)  # np.array(problem.zu)
        self._pi = np.ones(self._N, float) / self._N  # weight of the GMM
        self.es = [CMA(self._xl, self._xu, seed=i) for i in range(self._N)]
        self._decompose = ASF() if g == 'TCH' else PBI(theta=5.)  # Tchebicheff()

        self.n_eval = 0
        self.n_gen = 0

        self._x_EP = np.zeros((0, D), float)
        self._f_EP = np.zeros((0, M), float)

        self._T = min(max(int(pop_size / 10.), 10), 20) if n_neighbor is None else n_neighbor
        dist = euclidean_distances(self._w, self._w)
        self._B = np.argsort(dist, axis=1)[:, 1:min(self._T + 1, self._N)]

        self.n_m2m = n_m2m  # 5  # if M == 2 else 7
        self.K = self.es[0].pop_size  # 4 + np.floor(3 * np.log(self.D))

        self._lilo = light_log
        if self._lilo:
            self._hist = {'x': None, 'g': None, 'f': [], 'f_EP': self._f_EP, 'x_EP': self._x_EP,
                          'fm': [], 'm': np.array(self.mu), 'C': self.cvm, 'u': self._pi.copy(), 'restart': []}
        else:
            self._hist = {'x': [], 'f': [], 'f_EP': self._f_EP, 'x_EP': self._x_EP, 'hv': [], 'igd': [],
                          'fm': [], 'm': [np.array(self.mu)], 'C': [], 'u': [], 'restart': []}
            self._hist['fm'].append(self._p.evaluate(self._hist['m'][0]))
        self._stat = Monitor()

        self._debt = [[GTuple() for _ in range(0)] for _ in range(self._N)]
        self._f_elites = np.full((self._N, self._M), np.inf, float)

        self.t_ca, self.t_cma, self.t_m2m, self.t_emma, self.t_share, self.t_sample = 0, 0, 0, 0, 0, 0

    @property
    def covin(self):
        return [cma.covin for cma in self.es]

    @property
    def lndet(self):
        return [cma.lndet for cma in self.es]

    def _importance_mixing_reuse(self, x, tar, pro, reuse, x_id):  # tar: target model, pro: proposal model
        p_tar = fast_ln_mvn1(x, self.es[tar].m, self.es[tar].covin, self.es[tar].lndet)  # [0]
        p_pro = fast_ln_mvn1(x, self.es[pro].m, self.es[pro].covin, self.es[pro].lndet)  # [0]
        if min(1., (1. - a_mrr) * np.exp(p_tar - p_pro)) > np.random.rand(1)[0] and \
                self.es[tar].n_samples + len(self._debt[tar]) + 1 < self.es[tar].pop_size:
            reuse[tar][self.es[tar].n_samples] = x_id
            self.es[tar].add_samples(x, np.zeros(self._M, float))
            self._debt[tar].append(GTuple(self.es[pro].m, self.es[pro].covin, self.es[pro].lndet))
            self._stat.reuse += 1

    def _importance_mixing_sample(self, tar):
        while self._debt[tar]:
            tik = time.time()
            x = self.es[tar].sample1()
            self.t_sample += time.time() - tik
            p_tar = fast_ln_mvn1(x, self.es[tar].m, self.es[tar].covin, self.es[tar].lndet)  # [0]
            pro = self._debt[tar].pop()
            p_pro = fast_ln_mvn1(x, pro.m, pro.covin, pro.lndet)  # [0]
            if max(a_mrr, 1. - np.exp(p_pro - p_tar)) > np.random.rand(1)[0]:
                return x, False
        tik = time.time()
        x = self.es[tar].sample1()
        self.t_sample += time.time() - tik
        return x, True

    def sample(self):
        draw = np.random.choice(range(self._N), self._N, p=self._pi)
        pop = np.zeros((self._N, self.D), float)
        reuse = [dict() for _ in range(self._N)]
        for i, k in enumerate(draw):
            pop[i], in_distribute = self._importance_mixing_sample(k)
            if in_distribute and self._reuse:
                for j in self._B[k]:
                    self._importance_mixing_reuse(pop[i], j, k, reuse, i)
        return pop, draw, reuse

    def _resample(self, pop, f, drawn, reuse_dict):
        new_from = [es.n_samples for es in self.es]
        for i in range(self._N):
            for j, k in reuse_dict[i].items():
                self.es[i].f[j] = f[k]

        for i in range(self._N):
            pick = np.where(drawn == i)[0]
            if len(pick):
                self.es[i].add_samples(pop[pick], f[pick])

        g0 = self._decompose.do(self._f_elites, self._w, utopian_point=self._z).flatten()
        for i, n in enumerate(new_from):
            if self.es[i].n_samples > n:
                g = self._decompose.do(self.es[i].f[n:], self._w[i], utopian_point=self._z).flatten()
                best = np.argmin(g)
                if g0[i] > g[best]:
                    self._f_elites[i] = self.es[i].f[n + best]

    @property
    def mu(self):
        return [self.es[i].m for i in range(self._N)]

    @property
    def cvm(self):
        return [self.es[i].cvm for i in range(self._N)]

    def evaluate(self, pop):
        pop_repaird = np.clip(pop, self._xl, self._xu)  # repair
        penalty = np.sqrt(np.sum((pop - pop_repaird) ** 2, axis=1))
        f0 = self._p.evaluate(pop_repaird)
        self._z = np.minimum(self._z, np.min(f0, axis=0))  # update z
        f = f0 + alpha * np.repeat(np.expand_dims(penalty, axis=1), self._M, 1)
        self.n_eval += len(f)
        return f, pop_repaird, f0

    def natural_ascent(self):
        g0 = self._decompose.do(self._f_elites, self._w, utopian_point=self._z).flatten()
        elites = np.full(self._N, -1, int)
        for i in np.random.permutation(np.arange(self._N)):
            if self.es[i].n_samples < 3 or self._debt[i] or not self._replace:
                continue
            g = self._decompose.do(self.es[i].f, self._w[self._B[i]], utopian_point=self._z, _type="many_to_many").T
            for k, j in enumerate(self._B[i]):
                if not self.es[j].n_samples:
                    continue
                pick = np.argmin(g[k])
                if g[k, pick] < g0[j]:  # and g_min < g_self[j]:
                    elites[j], self._f_elites[j], g0[j] = i, self.es[i].f[pick], g[k, pick]
        models = [deepcopy(self.es[i]) if i >= 0 else None for i in elites]

        for i, model in enumerate(models):
            if model is not None:
                self.es[i] = model  # self._models[i]
                self._stat.replace += 1
                self._debt[i] = []
            elif self.es[i].n_samples < self.es[i].pop_size or self._debt[i]:
                continue
            tiktok = time.time()
            self.es[i].update(self._decompose.do(self.es[i].f, self._w[i], utopian_point=self._z).flatten())
            self.t_cma += time.time() - tiktok
            self._stat.update += 1

    def emira(self, epoch=10):  # expectation maximization, exploitation #TODO: change it back to epoch=100
        pop = self._x_EP
        if not len(pop):
            return
        # p_gm, p_mvn = p_gmm(pop, self._pi, self.mu, self.cvm)
        # print(p_gm)
        p_gm, p_mvn = p_gmm_fast(pop, self._pi, self.mu, self.covin, self.lndet)
        # print(p_gm)
        # print('-------------------')
        pi = np.ones(self._N, float) / self._N

        entropy = np.exp([es.lndet for es in self.es]) + 1e-50
        var = np.var(self._w, axis=1)
        # _alpha = 1. + np.maximum(entropy / np.sum(entropy), np.exp(var) / np.sum(np.exp(var)))
        _alpha = 1. + np.maximum(entropy / np.sum(entropy), var / np.sum(var))

        _lambda = len(pop) + np.sum(_alpha)  # + beta * np.sum(entropy)
        for i in range(epoch):
            z = p_mvn * np.transpose([pi]) / np.maximum(pi.dot(p_mvn), epsilon)
            pi = (_alpha + np.sum(z, axis=1)) / _lambda  # + beta * entropy
            # print(i, pi)
        pi = np.clip(pi, 0., 1.)
        self._pi = pi / np.sum(pi)
        if np.any(np.isnan(self._pi)) or np.any(np.isinf(self._pi)):
            self._pi = np.full(len(self._pi), 1. / len(self._pi), float)

    def update_archive(self, pop, f):
        if len(self._f_EP):
            pop = np.vstack((self._x_EP, pop))
            f = np.vstack((self._f_EP, f))
        m2m = []
        clusters = np.argmin(cosine_distances(f - self._z, self._w), axis=1)
        for i in range(len(self._w)):
            candi = np.where(clusters == i)[0]
            pick = []
            k = 0
            if len(candi):
                xi, fi = pop[candi], f[candi]
                fronts = fast_non_dominated_sort(fi)
                for j, front in enumerate(fronts):
                    front = np.array(front, int)
                    if k + len(front) > self.n_m2m:
                        dist = calc_crowding_distance(fi[front, :])
                        idx = np.array(heapq.nlargest(self.n_m2m - k, range(len(front)), dist.__getitem__), int)
                    elif k == self.n_m2m:
                        break
                    else:
                        idx = np.arange(len(front))
                    pick.append(candi[front[idx]])
                    k += len(pick[-1])
            if len(pick) < self.n_m2m:
                pick.append(np.random.choice(range(len(f)), self.n_m2m - k, replace=False))
            m2m.append(np.hstack(pick))
        pick = np.unique(np.hstack(m2m))
        self._x_EP, self._f_EP = pop[pick], f[pick]

    def evolve(self):
        tik = time.time()
        pop, z, reuse_dict = self.sample()
        self.t_share += time.time() - tik
        f, pop_r, fr = self.evaluate(pop)
        self._resample(pop, f, z, reuse_dict)
        tik = time.time()
        self.natural_ascent()
        self.t_ca += time.time() - tik
        if self._ra:
            tik = time.time()
            self.update_archive(pop_r, fr)
            tok = time.time()
            self.t_m2m += tok - tik
            self.emira()
            self.t_emma += time.time() - tok

        self.n_gen += 1
        return pop, f

    def log(self, pop, f):
        self._hist['f'].append(f)
        if not self._lilo:  # and not self.n_eval % 50000:
            self._hist['x'].append(pop)
            self._hist['x_EP'], self._hist['f_EP'] = self._x_EP, self._f_EP
            self._hist['m'].append(np.array(self.mu))
            if self._igd is not None:
                self._hist['fm'].append(self._p.evaluate(np.array(self.mu)))
            self._hist['u'].append(self._pi.copy())
            self._hist['C'].append(self.cvm)
            '''self._hist['m'] = np.array(self.mu)
            self._hist['fm'] = self._p.evaluate(np.array(self.mu))
            self._hist['u'] = self._pi.copy()
            self._hist['C'] = self.cvm'''
        else:
            x = np.vstack((self._hist['x'], pop)) if self._hist['x'] is not None else pop
            # g = self._decompose.do(f, self._w, utopian_point=self._p.zl, _type="many_to_many")
            g = self._decompose.do(f, self._w, utopian_point=self._z, _type="many_to_many")
            if self._hist['g'] is not None:
                g = np.vstack((self._hist['g'], g))
            pick = np.unique(np.argmin(g, axis=0))
            self._hist['x'], self._hist['g'] = x[pick], g[pick]

    def solve(self, n_evals=10000, verbose=True):
        self._verbose = verbose
        tik, tok = time.time(), time.time()
        while self.n_eval <= n_evals:
            pop, f = self.evolve()
            self.log(pop, f)
            if self.n_gen % 10:
                continue
            if self._verbose:
                igd = self._igd(f) if self._igd is not None else 1.
                hv = self._hv(f)
                tok = time.time()
                print(f'{self.n_gen}, EP: {len(self._x_EP)}, Evl: {self.n_eval}, #RU: {self._stat.reuse}, '
                      f'#RP: {self._stat.replace}, #UD: {self._stat.update}, '
                      f'HV: {hv:.4f}, IGD: {igd:.4f}, Z: {self._z}, {tok - tik:.2f}s')
                if not self._lilo:
                    self._hist['hv'].append(hv)
                    if self._igd is not None:
                        self._hist['igd'].append(igd)
                tik = time.time()
            self._stat.reset()
        if self._lilo:
            self._hist['m'] = np.array(self.mu)
            self._hist['u'] = self._pi
            self._hist['C'] = self.cvm
        print(f'Time of sample: {self.t_sample:.2f}s | share: {self.t_share:.2f}s | CA: {self.t_ca:.2f}s | '
              f'CMA: {self.t_cma:.2f}s | M2M: {self.t_m2m:.2f}s | EMRA: {self.t_emma:.2f}s')
        return self._hist


if __name__ == '__main__':
    from Problems import P1, HoneyComb
    from MORL import MuJoCo
    problem = P1(20)  # MuJoCo('hopper', ts=300, n_job=10)  # HoneyComb()  #
    moesd = MOESD(problem,
                  pop_size=105,
                  seed=0)
    res_cma = moesd.solve(n_evals=100000)
