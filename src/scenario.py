from enum import Enum
from random import randint,sample

import circuit_template as cp
import metric as mt
import numpy as np
from scipy import stats
import copy

class ScenarioType(Enum):
    S1 = "Anneau de Sugiyama"
    S2 = "Balayage en densité"
    S3 = "Freinage d'urgence"




class Scenario:
    def __init__(self, scenario=ScenarioType.S1, single_lane=True,eps=0.1):
        self.eps           = eps
        self.single_lane   = single_lane
        self.x_hist        = list()
        self.v_hist        = list()
        self.gap_hist      = list()
        self.veh           = dict()
        self.scenario      = scenario
        self.n_lanes       = 1 if single_lane else 2*cp.N_LANES
        self.seeds         = list(range(2)) #TODO: Remettre à 20 une fois les tests validés
        self.v_equilibre   = 30
        self.t_end         = 600
        self.t_w           = 300
        self.dt            = 0.1
        self.params        = {"v0": self.v_equilibre,               # vitesse désirée (d'équilibre) (m/s)
                              "s0": 2.0,                            # distance pare-chocs (m)
                              "T": 1.5,                             # temps inter-véhiculaire (s)
                              "a_max": 3,                           # accélération max (m/s^2)
                              "b": 9,                               # décélération de confort (m/s^2)
                              "delta": 4.0,                         # Exposant d'accélération (loi IDM)
                              "t": 0.0,                             # temps de simulation (s)
                              "direction": +1,
                              "strategy": cp.Strategy.dampStopNGo,
                              "forced": {}}        
        match scenario:
            case ScenarioType.S1:
                # 1m de perturbations toujours a ajouter et le min gap est WRONG
                self.circ_stad      = cp.make_circle(230.0)
                self.veh[22]        = [] 
                for seed in self.seeds:
                    veh             = cp.place_vehicles(self.circ_stad, 22, "uniform", 0, seed) #J'ai 0 de manière arbitraire, il est pas utilisé dans le cas de uniform                        
                    veh["v"][:]     = 0.0
                    rng             = np.random.default_rng(seed)
                    veh["s"]        = np.mod(veh["s"] + rng.uniform(-1, 1, size=len(veh["s"])), self.circ_stad.L)
                    self.veh[22].append(veh)

            case ScenarioType.S2:
                min_gap          = 2.0
                self.circ_stad   = cp.make_stadium()
                n_max            = int(self.circ_stad.L // (cp.VEH_LENGTH + min_gap))
                N_values         = list(range(10,n_max+1,10))
                if N_values[-1] != n_max:
                    N_values.append(n_max)
                for N in N_values:
                    self.veh[N]  = []
                    for seed in self.seeds:
                        self.veh[N].append(cp.place_vehicles(self.circ_stad, N, "random", min_gap, seed))
                        
            case ScenarioType.S3:
                self.N              = 40 if self.single_lane else 40//(2*cp.N_LANES)
                self.veh[self.N]    = []
                self.circ_stad      = cp.make_stadium()
                self.veh[self.N].append(cp.place_vehicles(self.circ_stad, self.N))
                self.t_w            = 200
                self.veh[self.N][0]["v"][:] = self.v_equilibre #Il faut encore fix la vitesse à l'equilibre, trouver comment l'avoir

        self.play_scenario()


    def _simulation_loop(self, veh, times, positions, speeds, accelerations, gaps, collisions, strategy=cp.Strategy.dampStopNGo):
        '''Prends 1 seed de veh avec ses 4 voies et run la simulation, update les tableaux'''
        self.params["strategy"] = strategy
        #_____MASK_____
        lanes = []
        if self.single_lane:
            # Seulement la voie 0 dans le sens direct
            idx = np.flatnonzero((veh["direction"] == +1) & (veh["lane"] == 0))
            lanes.append(idx)
        else:
            for direction in (+1, -1):
                for lane in range(cp.N_LANES):
                    idx = np.flatnonzero((veh["direction"] == direction) & (veh["lane"] == lane))
                    lanes.append(idx)
        
        #_____TABLES_INITIALIZATION_____
        for lane, indices in enumerate(lanes):
            positions[lane, 0]     = veh["s"][indices]
            speeds[lane][0]        = veh["v"][indices]
            accelerations[lane][0] = 0
            gaps[lane][0] = cp.neighbours(veh, self.circ_stad.L)[1][indices]
            
        for k, t in enumerate(times[1:],start=1):
            for lane, indices in enumerate(lanes):
                #_____STEP_____
                is_braking = False
                if self.scenario == ScenarioType.S3:
                    k_start           = round(200.0 / self.dt)
                    k_end             = round(203.0 / self.dt)
                    is_braking        = (lane == 0
                                        and k_start <= k <= k_end)                         
                self.params["forced"] = {0: -cp.BMAX} if is_braking else {}

                # passed the direction to step, needs to handle the direction in which to step (and add it in argument too)
                self.params["t"] = t
                self.params["direction"] = veh["direction"][indices[0]]
                s_new, v_new, infos = cp.step(veh["s"][indices], veh["v"][indices], self.dt, self.circ_stad, self.params)
                veh["s"][indices], veh["v"][indices] = s_new, v_new

                #_____UPDATING_THE_TABLES_____
                positions[lane, k]     = positions[lane, k - 1] + infos["dist"] #valeur après collisioon
                speeds[lane][k]        = v_new #valeur après collision
                accelerations[lane][k] = infos["a_eff"]
                gaps[lane][k]          = infos["gap"] # gap avant la collision
                if len(infos["impacts"]) > 0: collisions[lane].extend(infos["impacts"])  # fix the impact output in step to match dan version of trajectory + impact avant la résolution de collision

        return times, positions, speeds, accelerations, gaps, collisions


    def play_scenario(self, confidence_level=0.95, strategy=cp.Strategy.dampStopNGo):
        '''NP for now, probably can do better time complexity (not a dictionary pro) -> hehe fixed ;)'''

        times = np.arange(0.0, self.t_end + self.dt, self.dt) #need to change this line, but thats how i pass times to the helop function for now
        self.results = dict()
        for N_veh, vehs in self.veh.items():
            simulations = [] # temp
            for simulation in vehs:
                # _____INIT TABLES_____
                # not up to date since now can overtake -> not fixed number of cars on one lane then
                times = np.arange(0.0, self.t_end + self.dt, self.dt)
                T = len(times)
                N = N_veh

                positions     = np.zeros((self.n_lanes, T, N))
                speeds        = np.zeros((self.n_lanes, T, N))
                accelerations = np.zeros((self.n_lanes, T, N))
                gaps          = np.zeros((self.n_lanes, T, N))
                collisions    = [[] for _ in range(self.n_lanes)]

                # _____SIMULATION_____
                simulations.append(self._simulation_loop(copy.deepcopy(simulation), times, positions, speeds, accelerations, gaps, collisions, strategy))
                
                #______BACKUP_________
                self.v_hist.append(speeds)
                self.gap_hist.append(gaps)
                self.x_hist.append(positions)
            self.results[N_veh] = self.compute_results(simulations, times, confidence_level)
            self.E_hist[N_veh]  = self.results[N_veh]["E_t"]
            print(f"N {N_veh}")
            self.print_results(self.results[N_veh])
        return self.results


    def compute_results(self, simulations, times, confidence_level):
        '''build the trajectories to extract the data from the simulations, then mean it to produce one piece of result'''
        #_____INIT_TABLES_____
        Q        = np.zeros((len(simulations), self.n_lanes))
        C        = np.zeros((len(simulations), self.n_lanes))
        D_max    = np.zeros((len(simulations), self.n_lanes))
        D_99     = np.zeros((len(simulations), self.n_lanes))
        sat      = np.zeros((len(simulations), self.n_lanes))
        E_t      = np.zeros((len(simulations), self.n_lanes))
        E_bar    = np.zeros((len(simulations), self.n_lanes))
        min_g    = np.zeros((len(simulations), self.n_lanes))
        eps_t    = np.full((len(simulations), self.n_lanes), np.nan)
        v_impact = np.full((len(simulations), self.n_lanes), np.nan)
        inf_eps  = np.full((len(simulations), self.n_lanes), np.nan)
        

        #_____BUILD_TRAJECTORIES_____
        trajectories = [
            [mt.Trajectory(times, pos[lane], spd[lane], acc[lane], gap[lane], col[lane], self.circ_stad.L)
                for lane in range(self.n_lanes)]
            for times, pos, spd, acc, gap, col in simulations]

        #_____BUILD_DATA_FROM_TRAJECTORIES_____
        for i, row in enumerate(trajectories):
            for j, traj in enumerate(row):
                Q[i, j]           = traj.flow_Q(self.t_w, self.t_end)
                C[i, j]           = traj.collision_count()
                D_max[i, j]       = traj.max_deceleration(self.t_w, self.t_end)
                D_99[i, j]        = traj.percentile_deceleration(self.t_w, self.t_end)
                sat[i, j]         = traj.saturation_fraction(self.t_w, self.t_end)
                E_t[i, j]         = traj.equilibrium_distance(self.w,self.t_end)
                E_bar[i, j]       = traj.mean_equilibrium_distance(self.t_w, self.t_end)
                min_g[i, j]       = traj.min_gap(self.t_w, self.t_end)
                eps_t[i, j]       = traj.convergence_time(self.eps, 203) if self.scenario == ScenarioType.S3 else None
                self.E_hist       = traj.equilibrium_distance()
                if traj.collision_count() > 0:
                    v_impact[i, j]    = traj.impact_speeds().mean()
                # convergence time for s3, need find epsilon (dunno)
                # E_barre/N pour S2, pas sur de comment faire pour celui ci, faire le plotlib dans cette methode i guess (probleme de demain anyway)
                
        measure             =  {"Q"    : self._mean_metric(Q, confidence_level),
                                    "C"       : self._mean_metric(C, confidence_level),
                                    "V_impact": self._mean_metric(v_impact, confidence_level),
                                    "D_max"   : self._mean_metric(D_max, confidence_level),
                                    "D_99"    : self._mean_metric(D_99, confidence_level),
                                    "sat"     : self._mean_metric(sat, confidence_level),
                                    "E_bar"   : self._mean_metric(E_bar, confidence_level),
                                    "E_t"     : self._mean_metric(E_t, confidence_level)}
            
        if self.scenario == ScenarioType.S3:
            measure["Min_gap"]              = self._mean_metric(min_g, confidence_level)
            inf_eps                         = np.isfinite(eps_t)
            eps_t[np.isinf(eps_t)]          = np.nan
            measure["Convergence_time"]     = self._mean_metric(eps_t, confidence_level)
            measure["Convergence_rate"]      = self._mean_metric(inf_eps, confidence_level)
        return measure


    def _mean_metric(self, metric, cl): 
        n    = np.sum(~np.isnan(metric), axis=0)
        mean = np.nanmean(metric, axis=0)
        std  = np.nanstd(metric, axis=0, ddof=1)
        error_margin = np.where(
            n >= 2,
            stats.t.ppf((1.0 + cl) / 2.0, df=np.maximum(n - 1, 1)) * (std / np.sqrt(np.maximum(n, 1))),
            0.0
        )
        return mean, error_margin


    def print_results(self, data):
        print(f"=== {self.scenario.value} ===")
        if self.single_lane:
            print("\n--- Voie unique (Direction +1, Lane 0) ---")
            for key, (mean, err) in data.items():
                m, e = mean[0], err[0]
                print(f"    {key:6s}: {m:8.3f} ± {e:7.3f}  [{m - e:8.3f}, {m + e:8.3f}]")
        else:
            idx = 0
            for direction in (+1, -1):
                print(f"\n--- Direction {direction:+d} ---")
                for lane in range(cp.N_LANES):
                    print(f"  Lane {lane}:")
                    for key, (mean, err) in data.items():
                        m, e = mean[idx], err[idx]
                        print(f"    {key:6s}: {m:8.3f} ± {e:7.3f}  [{m - e:8.3f}, {m + e:8.3f}]")
                    idx += 1
