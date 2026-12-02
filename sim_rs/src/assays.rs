use crate::kuramoto::{KuramotoNetwork, SimParams, Topology, TrialSummary};
use crate::math::{
    compute_p1, compute_p1_small_eps, deff_compound, kaplan_meier, ks_test_exponential, ols,
    percentiles, r_to_kappa, symmetric_eigenvalues,
};
use std::f64::consts::PI;
use std::thread;

fn jf(v: f64) -> String {
    if v.is_finite() {
        format!("{:.10}", v)
    } else {
        "null".to_string()
    }
}

fn jarr_f(vals: &[f64]) -> String {
    let items: Vec<String> = vals.iter().map(|&v| jf(v)).collect();
    format!("[{}]", items.join(", "))
}

fn jarr_u(vals: &[usize]) -> String {
    let items: Vec<String> = vals.iter().map(|v| v.to_string()).collect();
    format!("[{}]", items.join(", "))
}

/// Run `n_trials` in parallel across `threads` worker threads with deterministic seeds
/// `base.seed .. base.seed + n_trials`.
pub fn run_trials_parallel(
    base: &SimParams,
    n_trials: usize,
    threads: usize,
    collect_phase_devs: Option<(usize, f64, f64)>,
) -> Vec<(TrialSummary, Vec<(f64, Vec<f64>)>)> {
    let n_threads = threads.max(1).min(n_trials.max(1));
    let mut results: Vec<Option<(TrialSummary, Vec<(f64, Vec<f64>)>)>> =
        (0..n_trials).map(|_| None).collect();

    thread::scope(|s| {
        let chunk_size = (n_trials + n_threads - 1) / n_threads;
        let mut handles = Vec::new();
        for t_id in 0..n_threads {
            let start = t_id * chunk_size;
            let end = (start + chunk_size).min(n_trials);
            if start >= end {
                continue;
            }
            let base_cl = base.clone();
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(end - start);
                for idx in start..end {
                    let mut p = base_cl.clone();
                    p.seed = base_cl.seed + (idx as u64);
                    let mut net = KuramotoNetwork::new(p);
                    let res = net.run_trial(collect_phase_devs);
                    local.push((idx, res));
                }
                local
            }));
        }
        for h in handles {
            for (idx, res) in h.join().expect("worker panicked") {
                results[idx] = Some(res);
            }
        }
    });

    results.into_iter().map(|o| o.unwrap()).collect()
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct MPoint {
    pub m: usize,
    pub n_hit: usize,
    pub n_trials: usize,
    pub hit_fraction: f64,
    pub tau_median_km: f64,
    pub tau_q25_km: f64,
    pub tau_q75_km: f64,
    pub tau_median_hits: f64,
    pub tau_mean_hits: f64,
    pub r_global_mean_all: f64,
    pub r_inter_mean_all: f64,
    pub r_inter_mean_hits: f64,
    pub r_intra_mean_all: f64,
    pub lambda_attempt_mean_hits: f64,
    pub lambda_attempt_mean_all: f64,
    pub domega_mean_all: f64,
}

#[derive(Debug, Clone)]
pub struct FitSummary {
    pub alpha_hat: f64,
    pub r2: f64,
    pub n: usize,
    pub intercept: f64,
    pub mean_neg_log_p1: f64,
    pub note: String,
}

fn mean_f(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        f64::NAN
    } else {
        vals.iter().sum::<f64>() / (vals.len() as f64)
    }
}

pub fn sweep_m(base: &SimParams, m_values: &[usize], n_trials: usize, threads: usize) -> Vec<MPoint> {
    let mut pts = Vec::with_capacity(m_values.len());
    for &m in m_values {
        let mut p = base.clone();
        p.m = m;
        let raw = run_trials_parallel(&p, n_trials, threads, None);
        let trials: Vec<TrialSummary> = raw.into_iter().map(|(tr, _)| tr).collect();

        let durations: Vec<f64> = trials.iter().map(|t| t.tau).collect();
        let events: Vec<bool> = trials.iter().map(|t| t.hit).collect();
        let km = kaplan_meier(&durations, &events);

        let hits: Vec<&TrialSummary> = trials.iter().filter(|t| t.hit).collect();
        let n_hit = hits.len();
        let hit_taus: Vec<f64> = hits.iter().map(|t| t.tau).collect();
        let (_, med_hits, _) = percentiles(&hit_taus);

        pts.push(MPoint {
            m,
            n_hit,
            n_trials,
            hit_fraction: (n_hit as f64) / (n_trials as f64),
            tau_median_km: km.median,
            tau_q25_km: km.q25,
            tau_q75_km: km.q75,
            tau_median_hits: if (n_hit as f64) / (n_trials as f64) >= 0.5 {
                med_hits
            } else {
                f64::NAN
            },
            tau_mean_hits: mean_f(&hit_taus),
            r_global_mean_all: mean_f(&trials.iter().map(|t| t.r_global).collect::<Vec<_>>()),
            r_inter_mean_all: mean_f(&trials.iter().map(|t| t.r_inter).collect::<Vec<_>>()),
            r_inter_mean_hits: mean_f(&hits.iter().map(|t| t.r_inter).collect::<Vec<_>>()),
            r_intra_mean_all: mean_f(&trials.iter().map(|t| t.r_intra_mean).collect::<Vec<_>>()),
            lambda_attempt_mean_hits: mean_f(
                &hits.iter().map(|t| t.lambda_attempt).collect::<Vec<_>>(),
            ),
            lambda_attempt_mean_all: mean_f(
                &trials.iter().map(|t| t.lambda_attempt).collect::<Vec<_>>(),
            ),
            domega_mean_all: mean_f(&trials.iter().map(|t| t.omega_spread).collect::<Vec<_>>()),
        });
    }
    pts
}

pub fn fit_theory_consistent(pts: &[MPoint], epsilon: f64, use_all_lambda: bool) -> FitSummary {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut neg_logs = Vec::new();
    let mut p1s = Vec::new();

    for pt in pts {
        let tau = pt.tau_median_km;
        let lam = if use_all_lambda {
            pt.lambda_attempt_mean_all
        } else {
            pt.lambda_attempt_mean_hits
        };
        let rbar = pt.r_inter_mean_all;
        if !(tau.is_finite() && tau > 0.0 && lam.is_finite() && lam > 0.0 && rbar > 0.01) {
            continue;
        }
        let kappa = r_to_kappa(rbar, 50.0);
        let p1 = compute_p1(epsilon, kappa);
        p1s.push(p1);
        if p1 > 0.0 && p1 < 1.0 {
            let nlp = -p1.ln();
            if nlp.is_finite() && nlp > 0.01 {
                xs.push(((pt.m - 1) as f64) * nlp);
                ys.push((tau * lam).ln());
                neg_logs.push(nlp);
            }
        }
    }

    if xs.len() < 3 {
        let mean_p1 = mean_f(&p1s);
        return FitSummary {
            alpha_hat: f64::NAN,
            r2: f64::NAN,
            n: xs.len(),
            intercept: f64::NAN,
            mean_neg_log_p1: f64::NAN,
            note: format!("insufficient valid points (n={}, mean_p1={:.4})", xs.len(), mean_p1),
        };
    }

    let fit = ols(&xs, &ys);
    FitSummary {
        alpha_hat: fit.slope,
        r2: fit.r2,
        n: fit.n,
        intercept: fit.intercept,
        mean_neg_log_p1: mean_f(&neg_logs),
        note: "ok".to_string(),
    }
}

pub fn fit_surrogate(pts: &[MPoint], epsilon: f64, use_all_lambda: bool) -> FitSummary {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let c = (2.0 * PI / epsilon).ln();

    for pt in pts {
        let tau = pt.tau_median_km;
        let lam = if use_all_lambda {
            pt.lambda_attempt_mean_all
        } else {
            pt.lambda_attempt_mean_hits
        };
        let rbar = pt.r_inter_mean_all;
        if !(tau.is_finite() && tau > 0.0 && lam.is_finite() && lam > 0.0 && rbar.is_finite()) {
            continue;
        }
        xs.push((1.0 - rbar) * ((pt.m - 1) as f64));
        ys.push((tau * lam).ln());
    }

    if xs.len() < 3 {
        return FitSummary {
            alpha_hat: f64::NAN,
            r2: f64::NAN,
            n: xs.len(),
            intercept: f64::NAN,
            mean_neg_log_p1: f64::NAN,
            note: "insufficient valid points".to_string(),
        };
    }

    let fit = ols(&xs, &ys);
    FitSummary {
        alpha_hat: fit.slope / c,
        r2: fit.r2,
        n: fit.n,
        intercept: fit.intercept,
        mean_neg_log_p1: f64::NAN,
        note: "ok".to_string(),
    }
}

fn format_sweep_json(name: &str, base: &SimParams, pts: &[MPoint]) -> String {
    let fit_th = fit_theory_consistent(pts, base.epsilon, false);
    let fit_th_all = fit_theory_consistent(pts, base.epsilon, true);
    let fit_sur = fit_surrogate(pts, base.epsilon, false);

    let ms: Vec<usize> = pts.iter().map(|p| p.m).collect();
    let nhits: Vec<usize> = pts.iter().map(|p| p.n_hit).collect();
    let ntr: Vec<usize> = pts.iter().map(|p| p.n_trials).collect();
    let hfracs: Vec<f64> = pts.iter().map(|p| p.hit_fraction).collect();
    let km_med: Vec<f64> = pts.iter().map(|p| p.tau_median_km).collect();
    let km_q25: Vec<f64> = pts.iter().map(|p| p.tau_q25_km).collect();
    let km_q75: Vec<f64> = pts.iter().map(|p| p.tau_q75_km).collect();
    let hit_med: Vec<f64> = pts.iter().map(|p| p.tau_median_hits).collect();
    let r_glob: Vec<f64> = pts.iter().map(|p| p.r_global_mean_all).collect();
    let r_inter_all: Vec<f64> = pts.iter().map(|p| p.r_inter_mean_all).collect();
    let r_inter_hits: Vec<f64> = pts.iter().map(|p| p.r_inter_mean_hits).collect();
    let r_intra_all: Vec<f64> = pts.iter().map(|p| p.r_intra_mean_all).collect();
    let lam_hits: Vec<f64> = pts.iter().map(|p| p.lambda_attempt_mean_hits).collect();
    let lam_all: Vec<f64> = pts.iter().map(|p| p.lambda_attempt_mean_all).collect();
    let domega: Vec<f64> = pts.iter().map(|p| p.domega_mean_all).collect();

    format!(
        r#"    "{name}": {{
      "params": {{
        "topology": "{topo}",
        "N": {n},
        "K": {k},
        "K_intra": {ki},
        "K_inter": {ke},
        "p_sparse": {ps},
        "omega_std": {os},
        "sigma": {sig},
        "T": {t},
        "dt": {dt},
        "r_threshold": {rthr},
        "epsilon": {eps},
        "dwell_time": {dw},
        "seed_start": {seed}
      }},
      "sweep": {{
        "M": {ms},
        "n_hit": {nhits},
        "n_trials": {ntr},
        "hit_fraction": {hfracs},
        "tau_median_km": {km_med},
        "tau_q25_km": {km_q25},
        "tau_q75_km": {km_q75},
        "tau_median_hits": {hit_med},
        "r_global_mean_all": {r_glob},
        "r_inter_mean_all": {r_inter_all},
        "r_inter_mean_hits": {r_inter_hits},
        "r_intra_mean_all": {r_intra_all},
        "lambda_attempt_mean_hits": {lam_hits},
        "lambda_attempt_mean_all": {lam_all},
        "domega_mean_all": {domega}
      }},
      "fit_theory_consistent": {{
        "alpha_hat": {th_a},
        "r2": {th_r2},
        "n": {th_n},
        "intercept": {th_int},
        "mean_neg_log_p1": {th_nlp},
        "note": "{th_note}"
      }},
      "fit_theory_consistent_all_lambda": {{
        "alpha_hat": {tha_a},
        "r2": {tha_r2},
        "n": {tha_n},
        "intercept": {tha_int},
        "note": "{tha_note}"
      }},
      "fit_surrogate": {{
        "alpha_hat": {sur_a},
        "r2": {sur_r2},
        "n": {sur_n},
        "intercept": {sur_int},
        "note": "{sur_note}"
      }}
    }}"#,
        name = name,
        topo = base.topology.as_str(),
        n = base.n,
        k = base.k,
        ki = base.k_intra,
        ke = base.k_inter,
        ps = base.p_sparse,
        os = base.omega_std,
        sig = base.sigma,
        t = base.t_total,
        dt = base.dt,
        rthr = base.r_threshold,
        eps = base.epsilon,
        dw = base.dwell_time,
        seed = base.seed,
        ms = jarr_u(&ms),
        nhits = jarr_u(&nhits),
        ntr = jarr_u(&ntr),
        hfracs = jarr_f(&hfracs),
        km_med = jarr_f(&km_med),
        km_q25 = jarr_f(&km_q25),
        km_q75 = jarr_f(&km_q75),
        hit_med = jarr_f(&hit_med),
        r_glob = jarr_f(&r_glob),
        r_inter_all = jarr_f(&r_inter_all),
        r_inter_hits = jarr_f(&r_inter_hits),
        r_intra_all = jarr_f(&r_intra_all),
        lam_hits = jarr_f(&lam_hits),
        lam_all = jarr_f(&lam_all),
        domega = jarr_f(&domega),
        th_a = jf(fit_th.alpha_hat),
        th_r2 = jf(fit_th.r2),
        th_n = fit_th.n,
        th_int = jf(fit_th.intercept),
        th_nlp = jf(fit_th.mean_neg_log_p1),
        th_note = fit_th.note,
        tha_a = jf(fit_th_all.alpha_hat),
        tha_r2 = jf(fit_th_all.r2),
        tha_n = fit_th_all.n,
        tha_int = jf(fit_th_all.intercept),
        tha_note = fit_th_all.note,
        sur_a = jf(fit_sur.alpha_hat),
        sur_r2 = jf(fit_sur.r2),
        sur_n = fit_sur.n,
        sur_int = jf(fit_sur.intercept),
        sur_note = fit_sur.note,
    )
}

/// Assay 1: Exact analytical calculations (Table 1, §3.1 examples & corners, §2.3 occupancy,
/// §2.4 physical hierarchy, Figure 3 D_eff, Figure 4 drug quadrants).
pub fn run_analytical_tables() -> String {
    let alpha = 0.7_f64;
    let eval_tau = |m: usize, r: f64, eps: f64, lam: f64| -> (f64, f64, f64, f64, f64) {
        let kappa = r_to_kappa(r, 100.0);
        let p1 = compute_p1(eps, kappa);
        let exp_val = alpha * ((m - 1) as f64);
        let tau_ms = 1000.0 * p1.powf(-exp_val) / lam;
        let p1_small = compute_p1_small_eps(eps, kappa);
        let tau_small_ms = 1000.0 * p1_small.powf(-exp_val) / lam;
        (kappa, p1, tau_ms, p1_small, tau_small_ms)
    };

    let table1_specs: [(&str, usize, f64, f64, f64, f64); 7] = [
        ("Base case", 8, 0.75, PI / 2.0, 126.0, 39.0),
        ("Lower M", 6, 0.75, PI / 2.0, 126.0, 25.0),
        ("Higher M", 10, 0.75, PI / 2.0, 126.0, 61.0),
        ("Lower r", 8, 0.65, PI / 2.0, 126.0, 75.0),
        ("Higher r", 8, 0.85, PI / 2.0, 126.0, 19.0),
        ("Narrower epsilon", 8, 0.75, PI / 3.0, 126.0, 105.0),
        ("Faster lambda_attempt", 8, 0.75, PI / 2.0, 189.0, 26.0),
    ];

    let mut table1_rows = Vec::new();
    for (label, m, r, eps, lam, pub_ms) in table1_specs {
        let (kappa, p1, tau_ms, p1_sm, tau_sm_ms) = eval_tau(m, r, eps, lam);
        table1_rows.push(format!(
            r#"    {{
      "row": "{label}",
      "M": {m},
      "r": {r},
      "epsilon_rad": {eps},
      "lambda_attempt_s_inv": {lam},
      "alpha": 0.7,
      "kappa": {kappa},
      "p1_exact": {p1},
      "tau_coh_exact_ms": {tau_ms},
      "p1_small_eps": {p1_sm},
      "tau_coh_small_eps_ms": {tau_sm_ms},
      "published_tau_coh_ms": {pub_ms},
      "diff_ms": {diff}
    }}"#,
            label = label,
            m = m,
            r = r,
            eps = jf(eps),
            lam = lam,
            kappa = jf(kappa),
            p1 = jf(p1),
            tau_ms = jf(tau_ms),
            p1_sm = jf(p1_sm),
            tau_sm_ms = jf(tau_sm_ms),
            pub_ms = pub_ms,
            diff = jf(tau_ms - pub_ms),
        ));
    }

    let (k70, p1_70, tau_70, _, _) = eval_tau(8, 0.70, PI / 2.0, 126.0);
    let (k80, p1_80, tau_80, _, _) = eval_tau(8, 0.80, PI / 2.0, 126.0);
    let (_, _, tau_opt, _, _) = eval_tau(6, 0.85, PI / 2.0, 189.0);
    let (_, _, tau_pess, _, _) = eval_tau(10, 0.65, PI / 2.0, 63.0);

    // Error propagation for alpha (§3.1 line 470)
    let (_, p1_base, tau_base, _, _) = eval_tau(8, 0.75, PI / 2.0, 126.0);
    let d_alpha = 0.1_f64;
    let lin_rel_err = 7.0 * (-p1_base.ln()) * d_alpha;
    let exact_up_rel = p1_base.powf(-7.0 * d_alpha) - 1.0;
    let exact_dn_rel = 1.0 - p1_base.powf(7.0 * d_alpha);

    // Phase delta pre-commit occupancy (§2.3 line 343)
    let occ_p070 = 0.70_f64.powf(4.9);
    let occ_p068 = 0.68_f64.powf(4.9);
    let occ_base = p1_base.powf(4.9);

    // Physical limits (§2.1, §2.4, §3.1) at T = 310 K
    let hbar = 1.054_571_817e-34_f64;
    let h_planck = 6.626_070_15e-34_f64;
    let kb = 1.380_649e-23_f64;
    let temp_k = 310.0_f64;
    let kbt = kb * temp_k;
    let tau_qsl_mt_nopi = hbar / (2.0 * kbt);
    let tau_qsl_ml_pi = PI * hbar / (2.0 * kbt);
    let tau_qsl_h_kbt = h_planck / kbt;
    let landauer_j = kbt * 2.0_f64.ln();
    let tau_power_landauer = 50.0 * landauer_j / 1e-4;
    let tau_power_bio = 1e7 * tau_power_landauer;

    // Figure 3: compound-symmetry D_eff(N, r)
    let gamma_deff = deff_compound(50.0, 0.7);
    let alpha_deff = deff_compound(500.0, 0.3);
    let fold = alpha_deff / gamma_deff;
    let sat_03 = 1.0 / 0.3_f64.powi(4);
    let sat_05 = 1.0 / 0.5_f64.powi(4);
    let sat_07 = 1.0 / 0.7_f64.powi(4);

    // Figure 4: drug quadrant ratios
    let base_ratio = 5.0 / 5.5;
    let psych_ratio = 8.5 / 2.0;
    let delir_ratio = 3.8 / 2.0;
    let anaes_ratio = 1.5 / 3.5;
    let stim_ratio = 6.0 / 9.0;

    format!(
        r#"{{
  "table1_sensitivity": [
{t1}
  ],
  "visual_binding_examples": {{
    "r_0_70": {{ "kappa": {k70}, "p1": {p1_70}, "tau_coh_ms": {tau_70}, "published_kappa": 2.0, "published_p1": 0.68, "published_tau_coh_ms": 54.0 }},
    "r_0_80": {{ "kappa": {k80}, "p1": {p1_80}, "tau_coh_ms": {tau_80}, "published_kappa": 2.9, "published_p1": 0.78, "published_tau_coh_ms": 27.0 }}
  }},
  "joint_parameter_corners": {{
    "optimistic_M6_r085_lam189": {{ "tau_coh_ms": {tau_opt}, "published_tau_coh_ms": 10.0 }},
    "pessimistic_M10_r065_lam63": {{ "tau_coh_ms": {tau_pess}, "published_tau_coh_ms": 190.0, "note": "Published text says 190 ms; exact numerical evaluation is 282.69 ms (2026 edition corrects to 282.686 ms)." }}
  }},
  "alpha_error_propagation_base": {{
    "p1_base": {p1_base},
    "tau_base_ms": {tau_base},
    "d_alpha": 0.1,
    "linear_rel_err": {lin_err},
    "exact_plus_rel_err": {ex_up},
    "exact_minus_rel_err": {ex_dn},
    "published_linear_rel_err": 0.22
  }},
  "phase_delta_occupancy": {{
    "at_p1_0_70_M8_alpha07": {{ "committed_frac": {occ70}, "precommit_frac": {pre70}, "published_committed_frac": 0.15 }},
    "at_p1_0_68_M8_alpha07": {{ "committed_frac": {occ68}, "precommit_frac": {pre68} }},
    "at_base_r075_M8_alpha07": {{ "committed_frac": {occb}, "precommit_frac": {preb} }}
  }},
  "physical_limits_T310K": {{
    "kBT_J": {kbt:.6e},
    "landauer_bit_J": {land:.6e},
    "tau_QSL_hbar_over_2kBT_s": {qsl1:.6e},
    "tau_QSL_pi_hbar_over_2kBT_s": {qsl2:.6e},
    "tau_QSL_h_over_kBT_s": {qsl3:.6e},
    "tau_power_landauer_s": {pwrl:.6e},
    "tau_power_bio_1e7_s": {pwrb:.6e},
    "ratio_tau_coh_39ms_over_pi_hbar_2kBT": {rat_qsl:.6e}
  }},
  "fig3_spatial_deff": {{
    "gamma_like_N50_r07": {{ "D_eff": {gd}, "published": 3.9 }},
    "alpha_like_N500_r03": {{ "D_eff": {ad}, "published": 99.0 }},
    "fold_change": {{ "value": {fold}, "published": 25.0 }},
    "saturation_inv_r4": {{
      "r_0_3": {{ "value": {s03}, "published": 123.0 }},
      "r_0_5": {{ "value": {s05} }},
      "r_0_7": {{ "value": {s07}, "published": 4.2 }}
    }}
  }},
  "fig4_pharmacological_ratios": {{
    "normal_waking": {{ "D_eff": 5.0, "Gamma_commit": 5.5, "tau_subj": {br} }},
    "psychedelics": {{ "D_eff": 8.5, "Gamma_commit": 2.0, "tau_subj": {pr}, "vs_baseline": "dilation", "matches_text": true }},
    "deliriants": {{ "D_eff": 3.8, "Gamma_commit": 2.0, "tau_subj": {dr}, "vs_baseline": "dilation", "matches_text": false, "note": "Text claims 'without time dilation', but plotted coordinates give ratio 1.90 > 0.909." }},
    "anaesthetics": {{ "D_eff": 1.5, "Gamma_commit": 3.5, "tau_subj": {ar}, "vs_baseline": "compression", "matches_text": true }},
    "stimulants": {{ "D_eff": 6.0, "Gamma_commit": 9.0, "tau_subj": {sr}, "vs_baseline": "compression", "matches_text": false, "note": "Text claims 'mild time expansion', but Eq. (11) and plotted coordinates give ratio 0.667 < 0.909 (compression)." }}
  }}
}}
"#,
        t1 = table1_rows.join(",\n"),
        k70 = jf(k70),
        p1_70 = jf(p1_70),
        tau_70 = jf(tau_70),
        k80 = jf(k80),
        p1_80 = jf(p1_80),
        tau_80 = jf(tau_80),
        tau_opt = jf(tau_opt),
        tau_pess = jf(tau_pess),
        p1_base = jf(p1_base),
        tau_base = jf(tau_base),
        lin_err = jf(lin_rel_err),
        ex_up = jf(exact_up_rel),
        ex_dn = jf(exact_dn_rel),
        occ70 = jf(occ_p070),
        pre70 = jf(1.0 - occ_p070),
        occ68 = jf(occ_p068),
        pre68 = jf(1.0 - occ_p068),
        occb = jf(occ_base),
        preb = jf(1.0 - occ_base),
        kbt = kbt,
        land = landauer_j,
        qsl1 = tau_qsl_mt_nopi,
        qsl2 = tau_qsl_ml_pi,
        qsl3 = tau_qsl_h_kbt,
        pwrl = tau_power_landauer,
        pwrb = tau_power_bio,
        rat_qsl = (tau_base / 1000.0) / tau_qsl_ml_pi,
        gd = jf(gamma_deff),
        ad = jf(alpha_deff),
        fold = jf(fold),
        s03 = jf(sat_03),
        s05 = jf(sat_05),
        s07 = jf(sat_07),
        br = jf(base_ratio),
        pr = jf(psych_ratio),
        dr = jf(delir_ratio),
        ar = jf(anaes_ratio),
        sr = jf(stim_ratio),
    )
}

/// Assay 2: Figure 1 topology sweeps (20 trials matching published protocol + 100-trial robustness
/// + modular with K_inter=0.15 as written in §3.1 text).
pub fn run_fig1_topology(threads: usize) -> String {
    let m_vals: Vec<usize> = (3..=10).collect();

    let p_mod = SimParams::fig1_base(Topology::Modular); // K_inter = 0.08
    let p_a2a = SimParams::fig1_base(Topology::AllToAll);
    let p_spr = SimParams::fig1_base(Topology::Sparse);

    let mut p_mod_015 = SimParams::fig1_base(Topology::Modular);
    p_mod_015.k_inter = 0.15;

    eprintln!("  [fig1] modular (20 trials, K_inter=0.08)...");
    let mod20 = sweep_m(&p_mod, &m_vals, 20, threads);
    eprintln!("  [fig1] all-to-all (20 trials)...");
    let a2a20 = sweep_m(&p_a2a, &m_vals, 20, threads);
    eprintln!("  [fig1] sparse (20 trials)...");
    let spr20 = sweep_m(&p_spr, &m_vals, 20, threads);

    eprintln!("  [fig1] modular (20 trials, K_inter=0.15 per text line 421)...");
    let mod015_20 = sweep_m(&p_mod_015, &m_vals, 20, threads);

    eprintln!("  [fig1] modular (100 trials, K_inter=0.08 robustness)...");
    let mod100 = sweep_m(&p_mod, &m_vals, 100, threads);
    eprintln!("  [fig1] all-to-all (100 trials robustness)...");
    let a2a100 = sweep_m(&p_a2a, &m_vals, 100, threads);
    eprintln!("  [fig1] sparse (100 trials robustness)...");
    let spr100 = sweep_m(&p_spr, &m_vals, 100, threads);

    let blocks = vec![
        format_sweep_json("modular_20trials_kinter008", &p_mod, &mod20),
        format_sweep_json("all_to_all_20trials", &p_a2a, &a2a20),
        format_sweep_json("sparse_20trials", &p_spr, &spr20),
        format_sweep_json("modular_20trials_kinter015", &p_mod_015, &mod015_20),
        format_sweep_json("modular_100trials_kinter008", &p_mod, &mod100),
        format_sweep_json("all_to_all_100trials", &p_a2a, &a2a100),
        format_sweep_json("sparse_100trials", &p_spr, &spr100),
    ];

    format!(
        r#"{{
  "published_reference": {{
    "modular": {{ "alpha_hat": 0.989, "r2": 0.975, "n": 5, "method": "theory_consistent", "saved_K_inter": 0.08, "text_K_inter": 0.15 }},
    "all_to_all": {{ "alpha_hat": 1.137, "r2": 0.779, "n": 8, "method": "surrogate" }},
    "sparse": {{ "alpha_hat": 0.121, "r2": 0.279, "n": 4, "method": "theory_consistent" }}
  }},
  "sweeps": {{
{blocks}
  }}
}}
"#,
        blocks = blocks.join(",\n")
    )
}

/// Assay 3: Figure 2 conditional exponentiality diagnostic (Test 1 in `supplementary_analyses.py`).
pub fn run_fig2_conditional_exp(threads: usize) -> String {
    let p = SimParams {
        n: 60,
        m: 5,
        k: 0.8,
        omega_std: 0.4,
        sigma: 0.15,
        topology: Topology::Modular,
        k_intra: 1.0,
        k_inter: 0.15,
        p_sparse: 0.03,
        t_total: 60.0,
        dt: 0.005,
        seed: 0,
        r_threshold: 0.5,
        epsilon: 2.0,
        dwell_time: 0.03,
        r_avg_start: 0.25,
    };
    let n_trials = 100usize;
    eprintln!("  [fig2] conditional exponentiality ({n_trials} trials, T=60s)...");
    let raw = run_trials_parallel(&p, n_trials, threads, None);
    let hits: Vec<TrialSummary> = raw.into_iter().map(|(t, _)| t).filter(|t| t.hit).collect();

    let taus: Vec<f64> = hits.iter().map(|t| t.tau).collect();
    let r_inters: Vec<f64> = hits.iter().map(|t| t.r_inter).collect();

    let mean_all = mean_f(&taus);
    let var_all = if taus.is_empty() {
        f64::NAN
    } else {
        taus.iter().map(|&v| (v - mean_all).powi(2)).sum::<f64>() / (taus.len() as f64)
    };
    let cv_all = var_all.sqrt() / mean_all;
    let (ks_d_all, ks_p_all) = ks_test_exponential(&taus, 1.0 / mean_all);

    // Tertile bins on r_inter
    let mut r_sorted = r_inters.clone();
    r_sorted.sort_by(|a, b| a.total_cmp(b));
    let q_idx = |frac: f64| -> f64 {
        if r_sorted.is_empty() {
            return f64::NAN;
        }
        let pos = frac * ((r_sorted.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let f = pos - (lo as f64);
        r_sorted[lo] * (1.0 - f) + r_sorted[hi] * f
    };
    let edges = [q_idx(0.0), q_idx(0.33), q_idx(0.67), q_idx(1.0)];

    let mut bins_json = Vec::new();
    for b in 0..3 {
        let r_lo = edges[b];
        let r_hi = edges[b + 1];
        let bin_taus: Vec<f64> = hits
            .iter()
            .filter(|t| {
                if b < 2 {
                    t.r_inter >= r_lo && t.r_inter < r_hi
                } else {
                    t.r_inter >= r_lo && t.r_inter <= r_hi
                }
            })
            .map(|t| t.tau)
            .collect();
        let m_tau = mean_f(&bin_taus);
        let v_tau = if bin_taus.is_empty() {
            f64::NAN
        } else {
            bin_taus.iter().map(|&v| (v - m_tau).powi(2)).sum::<f64>() / (bin_taus.len() as f64)
        };
        let cv = v_tau.sqrt() / m_tau;
        let rate = 1.0 / m_tau;
        let (ks_d, ks_p) = ks_test_exponential(&bin_taus, rate);
        bins_json.push(format!(
            r#"    {{
      "bin": {b},
      "r_lo": {r_lo},
      "r_hi": {r_hi},
      "n": {n},
      "mean_tau_s": {mt},
      "cv": {cv},
      "rate_s_inv": {rt},
      "ks_D": {kd},
      "ks_p": {kp}
    }}"#,
            b = b,
            r_lo = jf(r_lo),
            r_hi = jf(r_hi),
            n = bin_taus.len(),
            mt = jf(m_tau),
            cv = jf(cv),
            rt = jf(rate),
            kd = jf(ks_d),
            kp = jf(ks_p),
        ));
    }

    format!(
        r#"{{
  "params": {{ "N": 60, "M": 5, "K": 0.8, "K_intra": 1.0, "K_inter": 0.15, "omega_std": 0.4, "sigma": 0.15, "T": 60.0, "dt": 0.005, "epsilon": 2.0, "r_threshold": 0.5, "n_trials": {n_trials} }},
  "n_hits": {nh},
  "hit_fraction": {hf},
  "unconditional": {{
    "mean_tau_s": {ma},
    "cv": {cva},
    "ks_D": {kda},
    "ks_p": {kpa}
  }},
  "r_inter_tertile_bins": [
{bins}
  ]
}}
"#,
        n_trials = n_trials,
        nh = hits.len(),
        hf = jf((hits.len() as f64) / (n_trials as f64)),
        ma = jf(mean_all),
        cva = jf(cv_all),
        kda = jf(ks_d_all),
        kpa = jf(ks_p_all),
        bins = bins_json.join(",\n"),
    )
}

/// Assay 4: Supplementary tests 2–4 (`epsilon`-scaling, PR vs fitted `alpha`, von Mises closure)
/// plus `sensitivity_checks.py` (`r_intra` vs `M`, and `T_dwell` = 15, 30, 60 ms).
pub fn run_supplementary(threads: usize) -> String {
    // --- Test 2: epsilon scaling ---
    eprintln!("  [supp] Test 2: epsilon scaling...");
    let eps_vals = [0.8, 1.0, 1.3, 1.6, 2.0];
    let eps_base = SimParams {
        n: 40,
        m: 4,
        k: 0.8,
        omega_std: 0.3,
        sigma: 0.08,
        topology: Topology::Modular,
        k_intra: 1.0,
        k_inter: 0.15,
        p_sparse: 0.03,
        t_total: 45.0,
        dt: 0.005,
        seed: 0,
        r_threshold: 0.55,
        epsilon: 1.0,
        dwell_time: 0.03,
        r_avg_start: 0.25,
    };
    let mut eps_rows = Vec::new();
    let mut eps_x = Vec::new();
    let mut eps_y = Vec::new();
    for &eps in &eps_vals {
        let mut p = eps_base.clone();
        p.epsilon = eps;
        let raw = run_trials_parallel(&p, 30, threads, None);
        let trials: Vec<TrialSummary> = raw.into_iter().map(|(t, _)| t).collect();
        let durs: Vec<f64> = trials.iter().map(|t| t.tau).collect();
        let evs: Vec<bool> = trials.iter().map(|t| t.hit).collect();
        let km = kaplan_meier(&durs, &evs);
        let n_hit = evs.iter().filter(|&&b| b).count();
        let hf = (n_hit as f64) / 30.0;
        if km.median.is_finite() && km.median > 0.0 && hf > 0.5 {
            eps_x.push((1.0 / eps).ln());
            eps_y.push(km.median.ln());
        }
        eps_rows.push(format!(
            r#"      {{ "epsilon": {eps}, "tau_median_km": {tm}, "n_hit": {nh}, "n_trials": 30, "hit_fraction": {hf} }}"#,
            eps = eps,
            tm = jf(km.median),
            nh = n_hit,
            hf = jf(hf),
        ));
    }
    let eps_fit = ols(&eps_x, &eps_y);
    let implied_alpha_eps = eps_fit.slope / 3.0; // M - 1 = 3

    // --- Test 3: Participation Ratio vs fitted alpha ---
    eprintln!("  [supp] Test 3: participation ratio vs fitted alpha...");
    let pr_base = SimParams {
        n: 60,
        m: 5,
        k: 0.8,
        omega_std: 0.3,
        sigma: 0.1,
        topology: Topology::Modular,
        k_intra: 1.0,
        k_inter: 0.15,
        p_sparse: 0.03,
        t_total: 60.0,
        dt: 0.005,
        seed: 0,
        r_threshold: 0.6,
        epsilon: 2.0,
        dwell_time: 0.03,
        r_avg_start: 0.25,
    };
    let pr_ms: Vec<usize> = (3..=8).collect();
    let pr_sweep = sweep_m(&pr_base, &pr_ms, 20, threads);
    let pr_fit_sur = fit_surrogate(&pr_sweep, pr_base.epsilon, false);
    let pr_fit_th = fit_theory_consistent(&pr_sweep, pr_base.epsilon, false);

    let mut pr_rows = Vec::new();
    let mut alpha_prs = Vec::new();
    for &m in &pr_ms {
        let mut p = pr_base.clone();
        p.m = m;
        // Average PR over 5 seeds (0..5) for stability
        let raw = run_trials_parallel(&p, 5, threads, Some((5, 0.25, 1.0)));
        let mut d_effs = Vec::new();
        for (_, samples) in &raw {
            let ns = samples.len();
            if ns < 2 {
                continue;
            }
            let mut means = vec![0.0; m];
            for (_, devs) in samples {
                for j in 0..m {
                    means[j] += devs[j];
                }
            }
            for j in 0..m {
                means[j] /= ns as f64;
            }
            let mut cov = vec![vec![0.0; m]; m];
            for (_, devs) in samples {
                for i in 0..m {
                    let di = devs[i] - means[i];
                    for j in i..m {
                        cov[i][j] += di * (devs[j] - means[j]);
                    }
                }
            }
            let denom = (ns - 1) as f64;
            for i in 0..m {
                for j in i..m {
                    cov[i][j] /= denom;
                    cov[j][i] = cov[i][j];
                }
            }
            let eigs: Vec<f64> = symmetric_eigenvalues(&cov)
                .into_iter()
                .filter(|&e| e > 1e-10)
                .collect();
            let s1: f64 = eigs.iter().sum();
            let s2: f64 = eigs.iter().map(|&e| e * e).sum();
            if s2 > 0.0 {
                d_effs.push((s1 * s1) / s2);
            }
        }
        let d_eff_mean = mean_f(&d_effs);
        let alpha_pr = d_eff_mean / ((m - 1) as f64);
        alpha_prs.push(alpha_pr);
        pr_rows.push(format!(
            r#"      {{ "M": {m}, "d_eff_pr_mean": {de}, "alpha_pr": {ap} }}"#,
            m = m,
            de = jf(d_eff_mean),
            ap = jf(alpha_pr),
        ));
    }
    let alpha_pr_overall = mean_f(&alpha_prs);

    // --- Test 4: von Mises model closure conditional on r_inter ---
    eprintln!("  [supp] Test 4: von Mises conditional-on-r closure...");
    let vm_base = SimParams {
        n: 60,
        m: 5,
        k: 0.8,
        omega_std: 0.3,
        sigma: 0.1,
        topology: Topology::Modular,
        k_intra: 1.0,
        k_inter: 0.15,
        p_sparse: 0.03,
        t_total: 60.0,
        dt: 0.005,
        seed: 0,
        r_threshold: 0.6,
        epsilon: 2.0,
        dwell_time: 0.03,
        r_avg_start: 0.25,
    };
    let vm_raw = run_trials_parallel(&vm_base, 30, threads, Some((10, 0.25, 0.75)));
    let mut all_samples: Vec<(f64, Vec<f64>)> = Vec::new();
    for (_, s) in vm_raw {
        all_samples.extend(s);
    }
    let mut r_all: Vec<f64> = all_samples.iter().map(|(r, _)| *r).collect();
    r_all.sort_by(|a, b| a.total_cmp(b));
    let q_vm = |frac: f64| -> f64 {
        let pos = frac * ((r_all.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let f = pos - (lo as f64);
        r_all[lo] * (1.0 - f) + r_all[hi] * f
    };
    let vm_edges = [q_vm(0.0), q_vm(0.25), q_vm(0.5), q_vm(0.75), q_vm(1.0)];
    let mut vm_bins_json = Vec::new();
    let mut vm_ratios = Vec::new();
    for b in 0..4 {
        let lo = vm_edges[b];
        let hi = vm_edges[b + 1];
        let mut r_sum = 0.0;
        let mut cos_sum = 0.0;
        let mut n_pts = 0usize;
        let mut n_angles = 0usize;
        for (rv, devs) in &all_samples {
            let in_bin = if b < 3 {
                *rv >= lo && *rv < hi
            } else {
                *rv >= lo && *rv <= hi
            };
            if in_bin {
                r_sum += *rv;
                n_pts += 1;
                for &d in devs {
                    cos_sum += d.cos();
                    n_angles += 1;
                }
            }
        }
        let r_mean = r_sum / (n_pts.max(1) as f64);
        let mean_cos = cos_sum / (n_angles.max(1) as f64);
        let kappa_exp = r_to_kappa(r_mean, 50.0);
        // Zero-mean von Mises MLE solves I_1(κ)/I_0(κ) = mean(cos(δψ))
        let kappa_mle = r_to_kappa(mean_cos, 50.0);
        let ratio = if kappa_exp > 0.0 {
            kappa_mle / kappa_exp
        } else {
            f64::NAN
        };
        if ratio.is_finite() {
            vm_ratios.push(ratio);
        }
        vm_bins_json.push(format!(
            r#"      {{ "bin": {b}, "r_lo": {lo}, "r_hi": {hi}, "r_mean": {rm}, "n_timepoints": {np}, "kappa_expected": {ke}, "kappa_mle": {km}, "ratio": {rt} }}"#,
            b = b,
            lo = jf(lo),
            hi = jf(hi),
            rm = jf(r_mean),
            np = n_pts,
            ke = jf(kappa_exp),
            km = jf(kappa_mle),
            rt = jf(ratio),
        ));
    }
    let vm_ratio_mean = mean_f(&vm_ratios);
    let vm_ratio_std = (vm_ratios
        .iter()
        .map(|&v| (v - vm_ratio_mean).powi(2))
        .sum::<f64>()
        / (vm_ratios.len().max(1) as f64))
        .sqrt();

    // --- Sensitivity Check 1: r_intra vs M (matching sensitivity_checks.py) ---
    eprintln!("  [supp] Sensitivity check 1: r_intra vs M...");
    let mut ri_base = SimParams::fig1_base(Topology::Modular);
    ri_base.t_total = 20.0;
    let mut ri_rows = Vec::new();
    let mut ri_vals = Vec::new();
    for m in 3..=10 {
        let mut p = ri_base.clone();
        p.m = m;
        p.seed = (m as u64) * 1000;
        let raw = run_trials_parallel(&p, 10, threads, None);
        let r_intras: Vec<f64> = raw.iter().map(|(t, _)| t.r_intra_mean).collect();
        let r_inters: Vec<f64> = raw.iter().map(|(t, _)| t.r_inter).collect();
        let ri_m = mean_f(&r_intras);
        let re_m = mean_f(&r_inters);
        ri_vals.push(ri_m);
        ri_rows.push(format!(
            r#"      {{ "M": {m}, "module_size_floor": {ms}, "r_intra_mean": {ri}, "r_inter_mean": {re} }}"#,
            m = m,
            ms = 100 / m,
            ri = jf(ri_m),
            re = jf(re_m),
        ));
    }
    let ri_min = ri_vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let ri_max = ri_vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    // --- Sensitivity Check 2: dwell_time = 15, 30, 60 ms ---
    eprintln!("  [supp] Sensitivity check 2: dwell_time = 15, 30, 60 ms...");
    let dwell_ms_vals = [15.0, 30.0, 60.0];
    let dwell_ms_m: Vec<usize> = vec![3, 4, 5, 6, 7];
    let mut dwell_blocks = Vec::new();
    let mut dwell_medians: Vec<Vec<f64>> = Vec::new();
    for &dms in &dwell_ms_vals {
        let mut p = SimParams::fig1_base(Topology::Modular);
        p.dwell_time = dms / 1000.0;
        let sw = sweep_m(&p, &dwell_ms_m, 20, threads);
        let meds: Vec<f64> = sw.iter().map(|x| x.tau_median_km).collect();
        let hfs: Vec<f64> = sw.iter().map(|x| x.hit_fraction).collect();
        dwell_medians.push(meds.clone());
        dwell_blocks.push(format!(
            r#"      {{ "dwell_ms": {dms}, "M": [3, 4, 5, 6, 7], "tau_median_km": {meds}, "hit_fraction": {hfs} }}"#,
            dms = dms,
            meds = jarr_f(&meds),
            hfs = jarr_f(&hfs),
        ));
    }
    // Max relative change vs 30ms across finite M points
    let mut max_rel_change = 0.0_f64;
    for i in 0..dwell_ms_m.len() {
        let base_t = dwell_medians[1][i];
        if base_t.is_finite() && base_t > 0.0 {
            for &alt in &[dwell_medians[0][i], dwell_medians[2][i]] {
                if alt.is_finite() {
                    max_rel_change = max_rel_change.max((alt - base_t).abs() / base_t);
                }
            }
        }
    }

    format!(
        r#"{{
  "test2_epsilon_scaling": {{
    "M": 4,
    "points": [
{eps_rows}
    ],
    "log_tau_vs_log_inv_eps_slope": {esl},
    "implied_alpha": {eia},
    "r2": {er2},
    "n": {en}
  }},
  "test3_participation_ratio_vs_alpha": {{
    "by_M": [
{pr_rows}
    ],
    "alpha_pr_mean": {apm},
    "alpha_fit_surrogate": {afs},
    "alpha_fit_surrogate_r2": {afsr},
    "alpha_fit_theory_consistent": {aft},
    "alpha_fit_theory_consistent_r2": {aftr},
    "ratio_surrogate_over_pr": {rspr},
    "ratio_theory_over_pr": {rtpr},
    "published_claim": "agreement within 15% across moderate-coherence regime"
  }},
  "test4_von_mises_closure": {{
    "bins": [
{vm_bins}
    ],
    "ratio_mean": {vm_rm},
    "ratio_std": {vm_rs},
    "published_ratio_mean": 1.06,
    "published_ratio_std": 0.12
  }},
  "sensitivity_r_intra_vs_M": {{
    "by_M": [
{ri_rows}
    ],
    "r_intra_min": {rimin},
    "r_intra_max": {rimax},
    "published_range": [0.66, 0.74]
  }},
  "sensitivity_dwell_time": {{
    "sweeps": [
{dw_blocks}
    ],
    "max_rel_change_vs_30ms_on_finite_km": {mrc},
    "published_claim": "< 5% change in median tau_coh across M"
  }}
}}
"#,
        eps_rows = eps_rows.join(",\n"),
        esl = jf(eps_fit.slope),
        eia = jf(implied_alpha_eps),
        er2 = jf(eps_fit.r2),
        en = eps_fit.n,
        pr_rows = pr_rows.join(",\n"),
        apm = jf(alpha_pr_overall),
        afs = jf(pr_fit_sur.alpha_hat),
        afsr = jf(pr_fit_sur.r2),
        aft = jf(pr_fit_th.alpha_hat),
        aftr = jf(pr_fit_th.r2),
        rspr = jf(pr_fit_sur.alpha_hat / alpha_pr_overall),
        rtpr = jf(pr_fit_th.alpha_hat / alpha_pr_overall),
        vm_bins = vm_bins_json.join(",\n"),
        vm_rm = jf(vm_ratio_mean),
        vm_rs = jf(vm_ratio_std),
        ri_rows = ri_rows.join(",\n"),
        rimin = jf(ri_min),
        rimax = jf(ri_max),
        dw_blocks = dwell_blocks.join(",\n"),
        mrc = jf(max_rel_change),
    )
}
