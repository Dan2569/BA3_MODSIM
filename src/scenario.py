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
        self.seeds         = list(range(20)) 
        self.v_equilibre   = cp.VLIM
        self.t_end         = 600
        self.t_w           = 300
        self.dt            = 0.1
        self.params = {
            # --- Physical parameters of the driving models ---
            "v0": 7,                                # desired speed [m/s]
            "s0": 2.0,                              # minimum bumper-to-bumper standstill gap [m]
            "T": 1.5,                               # safe time headway [s] (CTH & IDM)
            "a_max": 1.0,                           # maximum comfortable acceleration [m/s²]
            "b": 1.5,                               # comfortable deceleration [m/s²]
            "b_leader": 2.0,                        # assumed maximum leader deceleration [m/s²] (Gipps)
            "delta": 4.0,                           # free-flow acceleration exponent (IDM)
            "tau": 1.0,                             # internal reaction time of Gipps' model [s]
            "rt": rt,                               # global driver perception delay [s]

            # --- Simulation state variables and control flags ---
            "viewed_gap": 0,                        # perceived gap at t - rt [m] (updated at each step)
            "viewed_v": 0,                          # perceived speed at t - rt [m/s] (updated at each step)
            "t": 0.0,                               # current simulation time [s]
            "direction": +1,                        # traffic direction (+1: forward, -1: opposite)
            "strategy": cp.Strategy.dampStopNGo,    # active driving strategy (CTH, IDM, or Gipps)
            "forced": {},                           # forced accelerations {veh_id: acc} (S3 braking)
            "fast": fast,                           # True: fast analytical integrator; False: solve_ivp
        }

        #_____SCENARIO_SETUP_____
        match scenario:
            case ScenarioType.S1:
                 # Circular loop (L = 230 m), 22 vehicles offset by ±1 m, v0 = 0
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
                # Density sweep by stage, random placement of N = 10 to n_max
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
                # Emergency braking in a stadium (N = 40), measured starting at t_w = 200 s
                self.N              = 40 if self.single_lane else 40//(2*cp.N_LANES)
                self.veh[self.N]    = []
                self.circ_stad      = cp.make_stadium()
                self.veh[self.N].append(cp.place_vehicles(self.circ_stad, self.N))
                self.t_w            = 200
                self.veh[self.N][0]["v"][:] = self.v_equilibre 
                s_e                 = self.circ_stad.L / self.N - cp.VEH_LENGTH
                self.veh[self.N][0]["v"][:] = max(0.0, min(self.params["v0"],
                                    (s_e - self.params["s0"]) / self.params["T"]))
        self.play_scenario()


    def _equilibrium_speed(self, N_veh, strategy):
        """Calculates the exact equilibrium velocity v_e for a given N and strategy"""
        s_e = self.circ_stad.L / N_veh - cp.VEH_LENGTH
        local_params = {**self.params, "strategy": strategy}

        f = lambda v: float(cp.acceleration(s_e, v, 0.0, local_params))
        if f(0.0) <= 0.0:
            return 0.0
        if f(local_params["v0"]) >= 0.0:
            return float(local_params["v0"])
        return brentq(f, 0.0, local_params["v0"])

    def _simulation_loop(self, veh, times, positions, speeds, accelerations, gaps, collisions, params):
        """Take 1 vehicle seed with its 4 lanes, run the simulation, and update the tables"""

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
                positions[lane, k]     = positions[lane, k - 1] + infos["dist"] # value after collision
                speeds[lane][k]        = v_new # value after collision
                accelerations[lane][k] = infos["a_eff"]
                gaps[lane][k]          = infos["gap"] # value after collision
                if len(infos["impacts"]) > 0: collisions[lane].extend(infos["impacts"])  

        return times, positions, speeds, accelerations, gaps, collisions

    #Made by IA
    def _run_single_seed(self, simulation, times, N_veh, strategy):
        """Allocates arrays and isolates parameters for the parallel execution of a seed"""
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
        """Run or load cached simulations for a given strategy and return aggregated metrics with confidence intervals"""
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
            return self.results

        #_____PARALLEL_SIMULATION_____
        times = np.arange(0.0, self.t_end + self.dt, self.dt) 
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

        #_____CACHE_SAVE_____
        with open(cache_file, "wb") as f:
            pickle.dump(self.results, f)

        return self.results


    def compute_results(self, simulations, times, confidence_level):
        """Build the trajectories to extract the data from the simulations, then mean it to produce one piece of result"""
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

#_____DEPRECATED_/_LEGACY_____
    @warnings.deprecated("Obsolete: Use visualization.make_comparison_table instead")
    def print_results(self, data):
        """
        [OBSOLETE] Raw console display of metrics.
        Replaced by visualization.make_comparison_table for the final rendering.
        """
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
