#_____IMPORTS_____
from enum import Enum
from random import randint,sample
from joblib import Parallel, delayed
import warnings
import os
import pickle
import circuit_template as cp
import metric as mt
import numpy as np
from scipy import stats
from scipy.optimize import brentq
import copy

#_____ENUM_SCENARIOS_____
class ScenarioType(Enum):
    S1 = "Anneau de Sugiyama"
    S2 = "Balayage en densité"
    S3 = "Freinage d'urgence"

class Scenario:
    def __init__(self, scenario=ScenarioType.S1, single_lane=True, fast=False, rt=0, eps=(0.1, 0.05, 0.01)):
        #_____ATTRIBUTES_&_PARAMS_____
        self.eps           = eps
        self.single_lane   = single_lane
        self.x_hist        = dict()
        self.v_hist        = dict()
        self.gap_hist      = dict()
        self.E_hist        = dict()
        self.veh           = dict()
        self.scenario      = scenario
        self.n_lanes       = 1 if single_lane else 2*cp.N_LANES
        self.seeds         = list(range(20)) #TODO: Remettre à 20 une fois les tests validés
        self.v_equilibre   = cp.VLIM
        self.t_end         = 600
        self.t_w           = 300
        self.dt            = 0.1
        self.params        = {"v0": 7,                              # vitesse désirée (m/s)
                              "s0": 2.0,                            # distance pare-chocs minimale (m)
                              "T": 1.5,                             # temps inter-véhiculaire (s)
                              "a_max": 1.0,                         # accélération max (m/s^2)
                              "b": 1.5,                             # décélération de confort (m/s^2)
                              "b_leader": 2.0,                      # décélération supposée du leader (m/s^2, Gipps)
                              "delta": 4.0,                         # exposant d'accélération (IDM)
                              "tau": 1.0,                           # pas de décision interne du modèle de Gipps (s) (plutot le reaction time du model)
                              "rt": rt,                              # temps de réaction / perception retardée (s)
                              "viewed_gap": 0,                      # gap perçu il y a rt secondes (rempli à chaque pas)
                              "viewed_v": 0,                        # vitesse perçue il y a rt secondes (rempli à chaque pas)
                              "t": 0.0,                             # temps de simulation (s)
                              "direction": +1,
                              "strategy": cp.Strategy.dampStopNGo,
                              "forced": {},
                              "fast": fast}

        #_____SCENARIO_SETUP_____
        match scenario:
            case ScenarioType.S1:
                # Anneau circulaire (L = 230 m), 22 véhicules perturbés de ±1 m, v0 = 0
                self.circ_stad      = cp.make_circle(230.0)
                self.N              = 22
                self.veh[self.N]    = []
                for seed in self.seeds:
                    veh             = cp.place_vehicles(self.circ_stad, 22, "uniform", 0, seed) #J'ai 0 de manière arbitraire, il est pas utilisé dans le cas de uniform
                    veh["v"][:]     = 0.0
                    rng             = np.random.default_rng(seed)
                    veh["s"]        = np.mod(veh["s"] + rng.uniform(-1, 1, size=len(veh["s"])), self.circ_stad.L)
                    self.veh[22].append(veh)

            case ScenarioType.S2:
                # Balayage en densité sur stade, placement aléatoire de N = 10 à n_max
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
                # Freinage d'urgence sur stade (N = 40), mesure dès t_w = 200 s
                self.N              = 40 if self.single_lane else 40//(2*cp.N_LANES)
                self.veh[self.N]    = []
                self.circ_stad      = cp.make_stadium()
                self.veh[self.N].append(cp.place_vehicles(self.circ_stad, self.N))
                self.t_w            = 200
                self.veh[self.N][0]["v"][:] = self.v_equilibre #Il faut encore fix la vitesse à l'equilibre, trouver comment l'avoir

        #self.play_scenario()
                s_e                 = self.circ_stad.L / self.N - cp.VEH_LENGTH
                self.veh[self.N][0]["v"][:] = max(0.0, min(self.params["v0"],
                                    (s_e - self.params["s0"]) / self.params["T"]))
        self.play_scenario()


    def _equilibrium_speed(self, N_veh, strategy):
        """Calcule la vitesse d'équilibre exacte v_e pour un N et une stratégie donnés."""
        s_e = self.circ_stad.L / N_veh - cp.VEH_LENGTH
        local_params = {**self.params, "strategy": strategy}

        f = lambda v: float(cp.acceleration(s_e, v, 0.0, local_params))
        if f(0.0) <= 0.0:
            return 0.0
        if f(local_params["v0"]) >= 0.0:
            return float(local_params["v0"])
        return brentq(f, 0.0, local_params["v0"])

    def _simulation_loop(self, veh, times, positions, speeds, accelerations, gaps, collisions, params):
        '''Prends 1 seed de veh avec ses 4 voies et run la simulation, update les tableaux'''

        #_____LANE_MASKS_____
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

        #_____TIME_INTEGRATION_LOOP_____
        for k, t in enumerate(times[1:],start=1):
            for lane, indices in enumerate(lanes):
                #_____STEP_____
                is_braking = False
                if self.scenario == ScenarioType.S3:
                    k_start           = round(200.0 / self.dt)
                    k_end             = round(203.0 / self.dt)
                    is_braking        = (lane == 0
                                        and k_start <= k < k_end)
                params["forced"] = {0: -cp.BMAX} if is_braking else {}

                # passed the direction to step, needs to handle the direction in which to step (and add it in argument too)
                params["t"] = t
                params["direction"] = veh["direction"][indices[0]]

                vision_mask = round(params["rt"] / self.dt)
                index_mask = max(k- 1- vision_mask, 0)
                params["viewed_gap"] = gaps[lane][index_mask]
                params["viewed_v"] = speeds[lane][index_mask]

                s_new, v_new, infos = cp.step(veh["s"][indices], veh["v"][indices], self.dt, self.circ_stad, params)
                veh["s"][indices], veh["v"][indices] = s_new, v_new

                #_____UPDATING_THE_TABLES_____
                positions[lane, k]     = positions[lane, k - 1] + infos["dist"] #valeur après collisioon
                speeds[lane][k]        = v_new #valeur après collision
                accelerations[lane][k] = infos["a_eff"]
                gaps[lane][k]          = infos["gap"] # gap après la collision
                if len(infos["impacts"]) > 0: collisions[lane].extend(infos["impacts"])  # fix the impact output in step to match dan version of trajectory + impact avant la résolution de collision

        return times, positions, speeds, accelerations, gaps, collisions

    #Made by IA
    def _run_single_seed(self, simulation, times, N_veh, strategy):
        """Alloue les tableaux et isole les paramètres pour l'exécution parallèle d'une seed."""
        # _____INIT-TABLES_____
        T = len(times)
        positions     = np.zeros((self.n_lanes, T, N_veh))
        speeds        = np.zeros((self.n_lanes, T, N_veh))
        accelerations = np.zeros((self.n_lanes, T, N_veh))
        gaps          = np.zeros((self.n_lanes, T, N_veh))
        collisions    = [[] for _ in range(self.n_lanes)]

        sim = copy.deepcopy(simulation)
        if self.scenario == ScenarioType.S3:
            sim["v"][:] = self._equilibrium_speed(N_veh, strategy)

        #_____LOCAL_PARAMS_____
        local_params = copy.deepcopy(self.params)
        local_params["strategy"] = strategy

        return self._simulation_loop(
            sim, times, positions, speeds,
            accelerations, gaps, collisions, local_params
        )


    def play_scenario(self, confidence_level=0.95, strategy=cp.Strategy.dampStopNGo,force_recompute=False):
        '''NP for now, probably can do better time complexity (not a dictionary pro) -> hehe fixed ;)'''
        #_____LOAD-DATA_____
        self.params["strategy"] = strategy

        #_____CACHE_CHECK_&_LOAD_____
        os.makedirs("cache", exist_ok=True)
        cache_file = f"cache/{self.scenario.name}_lanes{self.n_lanes}_seeds{len(self.seeds)}_{strategy.name}_rt{self.params['rt']}.pkl"
        if not force_recompute and os.path.exists(cache_file): #Chargement instantané si déjà calculé
            with open(cache_file, "rb") as f:
                self.results = pickle.load(f)
            for N_veh, res in self.results.items():
                self.E_hist[N_veh] = res["E_t"]
                #print(f"N {N_veh} (chargé depuis le cache)")
                #self.print_results(res)
            return self.results

        #_____PARALLEL_SIMULATION_____
        times = np.arange(0.0, self.t_end + self.dt, self.dt) #need to change this line, but thats how i pass times to the helop function for now
        self.results = dict()
        for N_veh, vehs in self.veh.items():
            # _____SIMULATION_____
            simulations = Parallel(n_jobs=-1)(
                delayed(self._run_single_seed)(sim, times, N_veh, strategy)
                for sim in vehs
            )

            #_____HISTORY_BACKUP_(1ST_SEED)_____
            _, pos0, spd0, _, gap0, _ = simulations[0]
            self.x_hist[(strategy, N_veh)]   = pos0.astype(np.float32)
            self.v_hist[(strategy, N_veh)]   = spd0.astype(np.float32)
            self.gap_hist[(strategy, N_veh)] = gap0.astype(np.float32)

            #_____COMPUTE_&_DISPLAY_____
            self.results[N_veh] = self.compute_results(simulations, times, confidence_level)
            self.E_hist[N_veh]  = self.results[N_veh]["E_t"]
            #print(f"N {N_veh}")
            #self.print_results(self.results[N_veh])

        #_____CACHE_SAVE_____
        with open(cache_file, "wb") as f:
            pickle.dump(self.results, f)

        return self.results


    def compute_results(self, simulations, times, confidence_level):
        '''build the trajectories to extract the data from the simulations, then mean it to produce one piece of result'''
        #_____INIT_TABLES_____
        Q        = np.zeros((len(simulations), self.n_lanes))
        C        = np.zeros((len(simulations), self.n_lanes))
        D_max    = np.zeros((len(simulations), self.n_lanes))
        D_99     = np.zeros((len(simulations), self.n_lanes))
        sat      = np.zeros((len(simulations), self.n_lanes))
        E_t      = np.zeros((len(simulations), self.n_lanes, len(times)))
        E_bar    = np.zeros((len(simulations), self.n_lanes))
        min_g    = np.zeros((len(simulations), self.n_lanes))
        eps_t    = dict()
        v_impact = np.full((len(simulations), self.n_lanes), np.nan)
        t_start  = 203.0 if self.scenario == ScenarioType.S3 else 0.0
        eps_t    = dict()
        for e in self.eps:
            eps_t[e] =  np.full((len(simulations), self.n_lanes), np.nan)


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
                D_max[i, j]       = traj.max_deceleration(self.t_w, self.t_end,0) if self.scenario == ScenarioType.S3 else traj.max_deceleration(self.t_w, self.t_end)
                D_99[i, j]        = traj.percentile_deceleration(self.t_w, self.t_end,0) if self.scenario == ScenarioType.S3 else traj.max_deceleration(self.t_w, self.t_end)
                sat[i, j]         = traj.saturation_fraction(self.t_w, self.t_end)
                E_t[i, j]         = traj.equilibrium_distance()
                E_bar[i, j]       = traj.mean_equilibrium_distance(self.t_w, self.t_end)
                min_g[i, j]       = traj.min_gap(self.t_w, self.t_end)
                if self.scenario in (ScenarioType.S1, ScenarioType.S3):
                    for e in self.eps:
                        eps_t[e][i, j] = traj.convergence_time(e, t_start)
                if traj.collision_count() > 0:
                    v_impact[i, j]    = traj.impact_speeds().mean()
                # convergence time for s3, need find epsilon (dunno)
                # E_barre/N pour S2, pas sur de comment faire pour celui ci, faire le plotlib dans cette methode i guess (probleme de demain anyway)

        #_____AGGREGATE_MEANS_____
        measure             =  {"Q"    : self._mean_metric(Q, confidence_level),
                                    "C"       : self._mean_metric(C, confidence_level),
                                    "V_impact": self._mean_metric(v_impact, confidence_level),
                                    "D_max"   : self._mean_metric(D_max, confidence_level),
                                    "D_99"    : self._mean_metric(D_99, confidence_level),
                                    "sat"     : self._mean_metric(sat, confidence_level),
                                    "E_bar"   : self._mean_metric(E_bar, confidence_level),
                                    "E_t"     : self._mean_metric(E_t, confidence_level)}

        #_____CONVERGENCE_ANALYSIS_____
        if self.scenario == ScenarioType.S3 or self.scenario == ScenarioType.S1:
            measure["Min_gap"]              = self._mean_metric(min_g, confidence_level)
            for e in self.eps:
                eps = eps_t[e]
                conv_rate = np.isfinite(eps).astype(float)
                eps[np.isinf(eps)] = np.nan
                measure[f"t_eps_{e}"]    = self._mean_metric(eps, confidence_level)
                measure[f"conv_rate_{e}"] = self._mean_metric(conv_rate, confidence_level)

        return measure


    def _mean_metric(self, metric, cl):
        #_____MEAN_&_CONFIDENCE_INTERVAL_____
        n    = np.sum(~np.isnan(metric), axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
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
        print(f"=== {self.params["strategy"]}  ===")
        #_____MEAN_&_CONFIDENCE_INTERVAL_____
        if self.single_lane:
            print("\n--- Voie unique (Direction +1, Lane 0) ---")
            for key, (mean, err) in data.items():
                if key == "E_t":
                            continue
                m, e = mean[0], err[0]
                print(f"    {key:6s}: {m:8.3f} ± {e:7.3f}  [{m - e:8.3f}, {m + e:8.3f}]")
        #_____DISPLAY_MULTI_LANE_____
        else:
            idx = 0
            for direction in (+1, -1):
                print(f"\n--- Direction {direction:+d} ---")
                for lane in range(cp.N_LANES):
                    print(f"  Lane {lane}:")
                    for key, (mean, err) in data.items():
                        if key == "E_t":
                            continue
                        m, e = mean[idx], err[idx]
                        print(f"    {key:6s}: {m:8.3f} ± {e:7.3f}  [{m - e:8.3f}, {m + e:8.3f}]")
                    idx += 1
