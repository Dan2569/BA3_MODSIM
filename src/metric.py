from dataclasses import dataclass
import circuit_template as cp
import numpy as np

#____STRATEGIES_&_CONSTANTS____
A_MAX = 3.0   # simulator acceleration limit [m/s²]
B_MAX = 9.0   # simulator deceleration limit [m/s²]

@dataclass
class Trajectory:
    t: np.ndarray          # (T,)
    x: np.ndarray          # (T, N) unfolded positions
    v: np.ndarray          # (T, N) speed
    a: np.ndarray          # (T, N) actual acceleration applied
    gap: np.ndarray        # (T, N) s_n distances from bumper to bumper
    collisions: list       # [(t, n, v_rel), ...]
    L: float               # circuit length
    l: float = cp.VEH_LENGTH   # vehicle length
    
    
    #_____HELPERS_&_MASKS_____
    def get_N(self):
        return self.x.shape[1]

    def get_s_e(self):
        return self.L / self.get_N() - self.l


    def _mask(self, t_w=None, t_end=None):
        t_w = self.t[0] if t_w is None else t_w
        t_end = self.t[-1] if t_end is None else t_end
        return (self.t >= t_w) & (self.t <= t_end)
    
    def exclusion(self,t_w=None,t_end=None,exclude=None):
        m = self._mask(t_w, t_end)
        a = self.a[m]
        if exclude is not None:
            keep = np.ones(a.shape[1], dtype=bool)
            keep[exclude] = False
            a = a[:, keep]
        return a

    #_____FLOW_METRICS_____
    def flow_Q(traj, t_w, t_end):
        i0 = np.argmin(np.abs(traj.t - t_w))
        i1 = np.argmin(np.abs(traj.t - t_end))
        dx = traj.x[i1] - traj.x[i0]
        return 3600 / (traj.L * (traj.t[i1] - traj.t[i0])) * dx.sum()
    
    #_____SAFETY_&_COLLISIONS_____
    def collision_count(self):
        return len(self.collisions)
    
    def impact_speeds(traj):
        return np.array([c[2] for c in traj.collisions])
    
    def min_gap(self,t_w=None, t_end=None):
        m = self._mask(t_w,t_end)
        return self.gap[m].min()

    #_____BRAKING_&_COMFORT_____
    def max_deceleration(self, t_w=None, t_end=None,exclude=None):
        a = self.exclusion(t_w,t_end,exclude)
        return np.max(np.maximum(0, -a))


    def percentile_deceleration(self, t_w=None, t_end=None, q=99,exclude=None):
        a = self.exclusion(t_w,t_end,exclude)
        return np.percentile(np.maximum(0, -a), q)


    def saturation_fraction(self, t_w=None, t_end=None,exclude=None):
        a = self.exclusion(t_w,t_end,exclude)
        return np.mean(np.isclose(a, -B_MAX))

    #_____EQUILIBRIUM_&_STABILITY_____
    def equilibrium_distance(self):
        s_e = self.get_s_e()
        v_bar = self.v.mean(axis=1, keepdims=True)                  # (T, 1)
        A = (self.gap - s_e) / s_e                                  # (T, N)
        B = (self.v - v_bar) / np.maximum(v_bar, 1.0)               # (T, N)
        C = self.a / A_MAX                                          # (T, N), 

        return np.sqrt((A**2 + B**2 + C**2).mean(axis=1))           # (T,)


    def mean_equilibrium_distance(self, t_w, t_end):
        E = self.equilibrium_distance()
        mask = (self.t >= t_w) & (self.t <= t_end)
        return E[mask].mean()

    def convergence_time(self, eps=1e-9,t_start=None):
        m = self._mask(t_start, None)
        E = self.equilibrium_distance()[m]
        t = self.t[m]
        above = np.where(E >= eps)[0]       # indices où E est encore trop grand
        if len(above) == 0:
            return 0.0                      # sous eps dès le départ (temps relatif = 0)
        if above[-1] == len(E) - 1:
            return np.inf                   # jamais stabilisé
        return t[above[-1] + 1] - t[0]
