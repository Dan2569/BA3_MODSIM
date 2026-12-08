import circuit_template as cp
from scenario import Scenario, ScenarioType
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd

#____STRATEGIES_&_CONSTANTS____
STRATEGIES = [
    cp.Strategy.dampStopNGo,
    cp.Strategy.minBreaks,
    cp.Strategy.maxVelocity,
]

LABELS = {
    cp.Strategy.dampStopNGo: "dampStopNGo",
    cp.Strategy.minBreaks:   "minBreaks",
    cp.Strategy.maxVelocity: "maxVelocity",
}

STYLES = {
    cp.Strategy.dampStopNGo: ("-",  2.0),
    cp.Strategy.minBreaks:   ("--", 2.0),
    cp.Strategy.maxVelocity: (":",  2.3),
}

measures = [
    ("Q (débit) [véh/h]", "Q"),
    ("C (collisions) [-]", "C"),
    ("V_impact (vitesse d'impact) [m/s]", "V_impact"),
    ("D_max (décélération maximale) [m/s²]", "D_max"),
    ("D_99 (décélération 99e centile) [m/s²]", "D_99"),
    ("sat (taux de saturation) [-]", "sat"),
    ("E_bar (distance moyenne à l'équilibre) [-]", "E_bar"),
    ("Min_gap (espacement minimal) [m]", "Min_gap"),
    ("t_eps_0.1 (temps de convergence, ε = 0.1) [s]", "t_eps_0.1"),
    ("conv_rate_0.1 (taux de convergence, ε = 0.1) [-]", "conv_rate_0.1"),
    ("t_eps_0.05 (temps de convergence, ε = 0.05) [s]", "t_eps_0.05"),
    ("conv_rate_0.05 (taux de convergence, ε = 0.05) [-]", "conv_rate_0.05"),
    ("t_eps_0.01 (temps de convergence, ε = 0.01) [s]", "t_eps_0.01"),
    ("conv_rate_0.01 (taux de convergence, ε = 0.01) [-]", "conv_rate_0.01"),
]



#____GRAPHIQUES S1____
def plot_s1_E(sc, results_by_strat):
    sc1 = sc
    t1 = np.arange(0.0, sc1.t_end + sc1.dt, sc1.dt)
    N_s1 = sc1.N

    fig, ax = plt.subplots(figsize=(12, 4.5))


    for strat in STRATEGIES:
        ls, lw = STYLES[strat]
        res = results_by_strat[strat]
        # E(t) moyen + IC 95%
        mean_E, err_E = res[N_s1]["E_t"]
        ax.plot(t1, mean_E[0], ls=ls, lw=lw, label=LABELS[strat])
        ax.fill_between(t1, mean_E[0] - err_E[0], mean_E[0] + err_E[0], alpha=0.18)

    ax.set_xlim(0, 60)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("E(t)")
    ax.set_title("Évolution de la distance à l'équilibre E(t) par rapport au temps")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    os.makedirs("../report/figures", exist_ok=True)
    plt.savefig("../report/figures/S1_E_single_lane.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def plot_s1_v0(sc, results_by_strat):
    sc1 = sc
    t1 = np.arange(0.0, sc1.t_end + sc1.dt, sc1.dt)
    N_s1 = sc1.N
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for strat in STRATEGIES:
        ls, lw = STYLES[strat]
        key = (strat, N_s1)
        if key not in sc1.v_hist:
            _, _, spd0, _, _, _ = sc1._run_single_seed(sc1.veh[N_s1][0], t1, N_s1, strat)
            v = spd0[0]
        else:
            v = sc1.v_hist[key][0]
        ax.plot(t1, v[:, 0], ls=ls, lw=lw, label=LABELS[strat])

    ax.axvline(sc1.t_w, color="k", ls="-.", lw=1.2, label="$t_w$ (début mesure)")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("v [m/s]")
    ax.set_title("Évolution de la vitesse du véhicule 0 (seed 0) en S1 par rapport au temps")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    os.makedirs("../report/figures", exist_ok=True)
    plt.savefig("../report/figures/S1_v0_single_lane.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

#____GRAPHIQUE_S2____
def plot_Q_C_D99_E_on_N(results_by_strat, lane=0):
    keys = [("Q", "Q [veh/h]"), ("C", "Collisions C"), ("D_99", "D99 [m/s²]"), ("E_bar", "Ē")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, (key, label) in zip(axes.flat, keys):
        for strat in STRATEGIES:
            by_N = results_by_strat[strat]
            Ns   = np.array(sorted(by_N))
            mean = np.array([by_N[N][key][0][lane] for N in Ns])
            err  = np.array([by_N[N][key][1][lane] for N in Ns])
            ls, lw = STYLES[strat]
            ax.plot(Ns, mean, ls=ls, lw=lw, marker="o", ms=3, label=LABELS[strat])
            ax.fill_between(Ns, mean - err, mean + err, alpha=0.2)
        ax.set_ylabel(label); ax.grid(True)
    for ax in axes[1]: ax.set_xlabel("N (véhicules)")
    axes[0, 0].legend()
    fig.tight_layout()
    os.makedirs("../report/figures", exist_ok=True)
    fig.savefig("../report/figures/S2_metrics_vs_N.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

#____GRAPHIQUES S3____
def plot_s3_E(sc, results_by_strat):
    N_s3 = sc.N
    sc3 = sc
    fig, ax = plt.subplots(figsize=(12, 4.5))
    t3 = np.arange(0.0, sc3.t_end + sc3.dt, sc3.dt)


    for strat in STRATEGIES:
        ls, lw = STYLES[strat]
        res = results_by_strat[strat]
        # E(t) moyen + IC 95%
        mean_E, err_E = res[N_s3]["E_t"]
        ax.plot(t3, mean_E[0], ls=ls, lw=lw, label=LABELS[strat])
        ax.fill_between(t3, mean_E[0] - err_E[0], mean_E[0] + err_E[0], alpha=0.18)

    ax.axvspan(200, 203, color="gray", alpha=0.25, label="Freinage forcé (3 s)")
    ax.set_xlim(190, 350)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("E(t)")
    ax.set_title("Évolution de la distance à l'équilibre E(t) par rapport au temps après freinage")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig("../report/figures/S3_E_single_lane.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def plot_s3_v0(sc, results_by_strat):
    N_s3 = sc.N
    sc3 = sc
    fig, ax = plt.subplots(figsize=(12, 4.5))
    t3 = np.arange(0.0, sc3.t_end + sc3.dt, sc3.dt)
    for strat in STRATEGIES:
        ls, lw = STYLES[strat]
        res = results_by_strat[strat]

        # Vitesse du véhicule 0 (celui qui freine d'urgence à t = 200 s)
        key = (strat, N_s3)
        if key not in sc3.v_hist:
            _, _, spd0, _, _, _ = sc3._run_single_seed(sc3.veh[N_s3][0], t3, N_s3, strat)
            v = spd0[0]
        else:
            v = sc3.v_hist[key][0]
        ax.plot(t3, v[:, 0], ls=ls, lw=lw, label=LABELS[strat])
    ax.axvline(sc3.t_w, color="k", ls="-.", lw=1.2, label="$t_w$ (début mesure)")
    ax.set_xlim(190, 350)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("v [m/s]")
    ax.set_title("Évolution de la vitesse du véhicule 0 par rapport au temps (freineur)")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig("../report/figures/S3_v0_single_lane.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

<<<<<<< HEAD

def _pareto(pts):
    front, best = [], np.inf
    for q, d in sorted(pts, reverse=True):
        if d < best:
            front.append((q, d)); best = d
    return front

def pareto_front(results_by_strat, lane=0):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    COLORS = {s: f"C{i}" for i, s in enumerate(STRATEGIES)}
    pts = []
    for strat in STRATEGIES:
        by_N = results_by_strat[strat]
        Ns   = sorted(by_N)
        q    = np.array([by_N[N]["Q"][0][lane]    for N in Ns])
        d    = np.array([by_N[N]["D_99"][0][lane] for N in Ns])
        c    = np.array([by_N[N]["C"][0][lane]    for N in Ns]) > 0
        ax.plot(q, d, "-", color=COLORS[strat], lw=1, alpha=0.5)
        ax.scatter(q[~c], d[~c], color=COLORS[strat], s=40, label=LABELS[strat])
        ax.scatter(q[c], d[c], facecolors="none", edgecolors=COLORS[strat], s=40)
        pts += list(zip(q[~c], d[~c]))

    ax.plot(*zip(*_pareto(pts)), "k--", lw=1.2, label="Front de Pareto (sans collision)")
    ax.scatter([], [], facecolors="none", edgecolors="gray", label="creux si collisions")
    ax.set_xlabel("Débit Q [véh/h]")
    ax.set_ylabel("D99 [m/s²]")
    ax.set_title("Front de Pareto des 3 stratégies (S2, un point par densité N)")
    ax.legend(fontsize=8); ax.grid(True)
    plt.tight_layout()
    plt.savefig("../report/figures/S2_Pareto.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
=======
#_____todo_____
def pareto_front(res, lane_count):
    pass
>>>>>>> refs/remotes/origin/develop

#____COMPARISON-TABLE____
def comparison_table(res, lane_count,N):
    data                    = dict()
    for strat_name , res in res.items():
        collection          =  []
        for _,key in measures:
            if key not in res[N]:
                collection.append("-")
            else:
                moy,err         = res[N][key][0][lane_count], res[N][key][1][lane_count]
            if np.isnan(moy):
                collection.append("-")
            else:
                collection.append(f"{moy:.3f} \u00b1 {err:.3f}")
                
            
        data[strat_name]    = collection
        
    df = pd.DataFrame(data)
    df.index                = [name for name,key in measures]
    display(
    df.style
    .set_caption(f"Comparaison des stratégies {N}")
    .set_table_styles([
        {
            'selector': 'caption',
            'props': [
                ('text-align', 'center'),
                ('font-size', '16px'),
                ('font-weight', 'bold')
            ]
        },
        {
            'selector': 'th', 
            'props': [('text-align', 'center')]
        }
    ])
    .set_properties(**{'text-align': 'center'})
    .background_gradient(cmap="Blues")
    .format(precision=2)
)
        
        
#_____todo_____
# --- POINT D'ENTRÉE UNIQUE POUR LE NOTEBOOK ---
def run_report(scenario_type, single_lane=True, force_recompute=False):
    """Orchestre le scénario complet : collecte, affichage du tableau et tracé des figures."""
    pass
