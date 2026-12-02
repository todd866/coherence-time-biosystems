use crate::math::{mean_resultant, wrap_angle};
use crate::rng::Rng;
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Topology {
    Modular,
    AllToAll,
    Sparse,
}

impl Topology {
    pub fn as_str(&self) -> &'static str {
        match self {
            Topology::Modular => "modular",
            Topology::AllToAll => "all-to-all",
            Topology::Sparse => "sparse",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SimParams {
    pub n: usize,
    pub m: usize,
    pub k: f64,
    pub omega_std: f64,
    pub sigma: f64,
    pub topology: Topology,
    pub k_intra: f64,
    pub k_inter: f64,
    pub p_sparse: f64,
    pub t_total: f64,
    pub dt: f64,
    pub seed: u64,
    pub r_threshold: f64,
    pub epsilon: f64,
    pub dwell_time: f64,
    pub r_avg_start: f64,
}

impl SimParams {
    pub fn fig1_base(topology: Topology) -> Self {
        let k_inter = match topology {
            Topology::Modular => 0.08,
            _ => 0.15,
        };
        Self {
            n: 100,
            m: 10,
            k: 0.7,
            omega_std: 0.3,
            sigma: 0.1,
            topology,
            k_intra: 1.0,
            k_inter,
            p_sparse: 0.03,
            t_total: 60.0,
            dt: 0.005,
            seed: 0,
            r_threshold: 0.6,
            epsilon: 1.0,
            dwell_time: 0.03,
            r_avg_start: 0.25,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct TrialSummary {
    pub seed: u64,
    pub hit: bool,
    pub tau: f64,
    pub censored: bool,
    pub r_global: f64,
    pub r_inter: f64,
    pub r_intra_mean: f64,
    pub r_inter_at_hit: f64,
    pub lambda_attempt: f64,
    pub omega_spread: f64,
}

pub struct KuramotoNetwork {
    pub p: SimParams,
    pub rng: Rng,
    pub omega: Vec<f64>,
    pub theta0: Vec<f64>,
    pub modules: Vec<usize>,
    pub mod_counts: Vec<usize>,
    pub row_sums: Vec<f64>,
    /// Sparse adjacency list: for each i, list of (j, weight A_ij)
    pub sparse_adj: Vec<Vec<(usize, f64)>>,
}

impl KuramotoNetwork {
    pub fn new(p: SimParams) -> Self {
        assert!(p.m >= 2, "M must be >= 2");
        assert!(p.n >= p.m, "N must be >= M");
        let mut rng = Rng::new(p.seed);
        let omega: Vec<f64> = (0..p.n).map(|_| rng.normal() * p.omega_std).collect();
        let theta0: Vec<f64> = (0..p.n).map(|_| rng.uniform(0.0, 2.0 * PI)).collect();

        // Match Python: np.repeat(np.arange(M), int(np.ceil(N / M)))[:N]
        let per_mod = (p.n + p.m - 1) / p.m;
        let mut modules = Vec::with_capacity(p.n);
        let mut mod_counts = vec![0usize; p.m];
        for m in 0..p.m {
            for _ in 0..per_mod {
                if modules.len() == p.n {
                    break;
                }
                modules.push(m);
                mod_counts[m] += 1;
            }
        }

        let mut row_sums = vec![1.0; p.n];
        let mut sparse_adj = Vec::new();
        match p.topology {
            Topology::AllToAll => {
                let rs = (p.n - 1) as f64;
                for v in &mut row_sums {
                    *v = rs;
                }
            }
            Topology::Modular => {
                for i in 0..p.n {
                    let c_same = (mod_counts[modules[i]] - 1) as f64;
                    let c_diff = (p.n - mod_counts[modules[i]]) as f64;
                    let rs = p.k_intra * c_same + p.k_inter * c_diff;
                    row_sums[i] = rs.max(1e-12);
                }
            }
            Topology::Sparse => {
                sparse_adj = vec![Vec::new(); p.n];
                for i in 0..p.n {
                    let mut deg = 0usize;
                    let mut nbrs = Vec::new();
                    for j in 0..p.n {
                        let u = rng.next_f64();
                        if i != j && u < p.p_sparse {
                            nbrs.push(j);
                            deg += 1;
                        }
                    }
                    let rs = (deg as f64).max(1e-12);
                    row_sums[i] = rs;
                    let w = 1.0 / rs;
                    sparse_adj[i] = nbrs.into_iter().map(|j| (j, w)).collect();
                }
            }
        }

        Self {
            p,
            rng,
            omega,
            theta0,
            modules,
            mod_counts,
            row_sums,
            sparse_adj,
        }
    }

    /// Single Euler-Maruyama step using exact O(N) coupling for Modular/AllToAll and CSR for Sparse.
    pub fn step_into(&mut self, theta: &[f64], next: &mut [f64], cos_buf: &mut [f64], sin_buf: &mut [f64], mod_c: &mut [f64], mod_s: &mut [f64]) {
        let n = self.p.n;
        let two_pi = 2.0 * PI;
        let sqrt_dt = self.p.dt.sqrt();
        let mut all_c = 0.0;
        let mut all_s = 0.0;

        for x in mod_c.iter_mut() {
            *x = 0.0;
        }
        for x in mod_s.iter_mut() {
            *x = 0.0;
        }

        for i in 0..n {
            let (s, c) = theta[i].sin_cos();
            cos_buf[i] = c;
            sin_buf[i] = s;
            all_c += c;
            all_s += s;
            let m = self.modules[i];
            mod_c[m] += c;
            mod_s[m] += s;
        }

        match self.p.topology {
            Topology::AllToAll => {
                for i in 0..n {
                    let coup = (all_s * cos_buf[i] - all_c * sin_buf[i]) / self.row_sums[i];
                    let drift = self.omega[i] + self.p.k * coup;
                    let noise = if self.p.sigma > 0.0 {
                        self.p.sigma * self.rng.normal() * sqrt_dt
                    } else {
                        0.0
                    };
                    next[i] = (theta[i] + drift * self.p.dt + noise).rem_euclid(two_pi);
                }
            }
            Topology::Modular => {
                let dk = self.p.k_intra - self.p.k_inter;
                let ki = self.p.k_inter;
                for i in 0..n {
                    let m = self.modules[i];
                    let s_eff = dk * mod_s[m] + ki * all_s;
                    let c_eff = dk * mod_c[m] + ki * all_c;
                    let coup = (s_eff * cos_buf[i] - c_eff * sin_buf[i]) / self.row_sums[i];
                    let drift = self.omega[i] + self.p.k * coup;
                    let noise = if self.p.sigma > 0.0 {
                        self.p.sigma * self.rng.normal() * sqrt_dt
                    } else {
                        0.0
                    };
                    next[i] = (theta[i] + drift * self.p.dt + noise).rem_euclid(two_pi);
                }
            }
            Topology::Sparse => {
                for i in 0..n {
                    let mut coup = 0.0;
                    for &(j, w) in &self.sparse_adj[i] {
                        coup += w * (theta[j] - theta[i]).sin();
                    }
                    let drift = self.omega[i] + self.p.k * coup;
                    let noise = if self.p.sigma > 0.0 {
                        self.p.sigma * self.rng.normal() * sqrt_dt
                    } else {
                        0.0
                    };
                    next[i] = (theta[i] + drift * self.p.dt + noise).rem_euclid(two_pi);
                }
            }
        }
    }

    /// Reference O(N^2) coupling drift (no RNG advance) for unit-testing O(N) exactness.
    #[cfg(test)]
    pub fn coupling_drift_naive(&self, theta: &[f64]) -> Vec<f64> {
        let n = self.p.n;
        let mut out = vec![0.0; n];
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let w = match self.p.topology {
                    Topology::AllToAll => 1.0 / self.row_sums[i],
                    Topology::Modular => {
                        let raw = if self.modules[i] == self.modules[j] {
                            self.p.k_intra
                        } else {
                            self.p.k_inter
                        };
                        raw / self.row_sums[i]
                    }
                    Topology::Sparse => self.sparse_adj[i]
                        .iter()
                        .find(|&&(nbr, _)| nbr == j)
                        .map(|&(_, w)| w)
                        .unwrap_or(0.0),
                };
                sum += w * (theta[j] - theta[i]).sin();
            }
            out[i] = self.omega[i] + self.p.k * sum;
        }
        out
    }

    /// Compute module-level `(r_m, psi_m)`, global `r`, and inter-module `(r_inter, psi_bar)`
    /// from current oscillator phases.
    pub fn compute_order_stats(
        &self,
        theta: &[f64],
        r_m: &mut [f64],
        psi_m: &mut [f64],
        mod_c: &mut [f64],
        mod_s: &mut [f64],
    ) -> (f64, f64, f64, bool) {
        let m_cnt = self.p.m;
        for m in 0..m_cnt {
            mod_c[m] = 0.0;
            mod_s[m] = 0.0;
        }
        let mut all_c = 0.0;
        let mut all_s = 0.0;
        for i in 0..self.p.n {
            let (s, c) = theta[i].sin_cos();
            all_c += c;
            all_s += s;
            let m = self.modules[i];
            mod_c[m] += c;
            mod_s[m] += s;
        }
        let r_global = (all_c / self.p.n as f64).hypot(all_s / self.p.n as f64);

        let mut all_above = true;
        let mut ic = 0.0;
        let mut is = 0.0;
        for m in 0..m_cnt {
            let cnt = self.mod_counts[m] as f64;
            let mc = mod_c[m] / cnt;
            let ms = mod_s[m] / cnt;
            let rm = mc.hypot(ms);
            let pm = ms.atan2(mc);
            r_m[m] = rm;
            psi_m[m] = pm;
            if rm < self.p.r_threshold {
                all_above = false;
            }
            let (ps, pc) = pm.sin_cos();
            ic += pc;
            is += ps;
        }
        ic /= m_cnt as f64;
        is /= m_cnt as f64;
        let r_inter = ic.hypot(is);
        let psi_bar = is.atan2(ic);

        let aligned = if all_above {
            let half_eps = 0.5 * self.p.epsilon;
            let mut ok = true;
            for m in 0..m_cnt {
                if wrap_angle(psi_m[m] - psi_bar).abs() > half_eps {
                    ok = false;
                    break;
                }
            }
            ok
        } else {
            false
        };

        (r_global, r_inter, psi_bar, aligned)
    }

    /// Run one full trial and compute all summary statistics matching `run_trials` in Python.
    /// Optionally collects sampled `(r_inter, delta_psi_vec)` every `sample_stride` steps on
    /// `[r_avg_start, 1.0]` (or `[0.25, 0.75]` if `end_frac` is given).
    pub fn run_trial(
        &mut self,
        collect_phase_devs: Option<(usize, f64, f64)>,
    ) -> (TrialSummary, Vec<(f64, Vec<f64>)>) {
        let n_steps = (self.p.t_total / self.p.dt).floor() as usize + 1;
        let dwell_steps = (self.p.dwell_time / self.p.dt).ceil() as usize;
        let start_idx = (self.p.r_avg_start * (n_steps as f64)) as usize;
        let domega_start = (0.1 * ((n_steps - 1) as f64)) as usize;
        let last_10_start = (0.9 * (n_steps as f64)) as usize;

        let mut theta = self.theta0.clone();
        let mut next = vec![0.0; self.p.n];
        let mut cos_buf = vec![0.0; self.p.n];
        let mut sin_buf = vec![0.0; self.p.n];
        let mut mod_c = vec![0.0; self.p.m];
        let mut mod_s = vec![0.0; self.p.m];
        let mut r_m = vec![0.0; self.p.m];
        let mut psi_m = vec![0.0; self.p.m];

        let mut consec = 0usize;
        let mut hit_step: Option<usize> = None;

        let mut r_inter_series = Vec::with_capacity(n_steps);
        let mut r_global_sum = 0.0;
        let mut r_intra_sum = 0.0;
        let mut post_count = 0usize;

        let mut omega_spread_sum = 0.0;
        let mut omega_spread_count = 0usize;

        let mut phase_samples: Vec<(f64, Vec<f64>)> = Vec::new();

        for step in 0..n_steps {
            let (rg, ri, psi_bar, aligned) =
                self.compute_order_stats(&theta, &mut r_m, &mut psi_m, &mut mod_c, &mut mod_s);
            r_inter_series.push(ri);

            if hit_step.is_none() {
                if aligned {
                    consec += 1;
                    if consec >= dwell_steps.max(1) {
                        hit_step = Some(step + 1 - dwell_steps.max(1));
                    }
                } else {
                    consec = 0;
                }
            }

            if step >= start_idx {
                r_global_sum += rg;
                let rm_avg: f64 = r_m.iter().sum::<f64>() / (self.p.m as f64);
                r_intra_sum += rm_avg;
                post_count += 1;
            }

            if let Some((stride, f_lo, f_hi)) = collect_phase_devs {
                let s_lo = (f_lo * (n_steps as f64)) as usize;
                let s_hi = (f_hi * (n_steps as f64)) as usize;
                if step >= s_lo && step < s_hi && (step - s_lo) % stride == 0 {
                    let devs: Vec<f64> = psi_m.iter().map(|&pm| wrap_angle(pm - psi_bar)).collect();
                    phase_samples.push((ri, devs));
                }
            }

            if step + 1 < n_steps {
                self.step_into(&theta, &mut next, &mut cos_buf, &mut sin_buf, &mut mod_c, &mut mod_s);
                if step >= domega_start {
                    let inv_dt = 1.0 / self.p.dt;
                    let mut sum = 0.0;
                    let mut sum2 = 0.0;
                    for i in 0..self.p.n {
                        let dth = wrap_angle(next[i] - theta[i]) * inv_dt;
                        sum += dth;
                        sum2 += dth * dth;
                    }
                    let mean = sum / (self.p.n as f64);
                    let var = (sum2 / (self.p.n as f64) - mean * mean).max(0.0);
                    omega_spread_sum += var.sqrt();
                    omega_spread_count += 1;
                }
                std::mem::swap(&mut theta, &mut next);
            }
        }

        let r_global = r_global_sum / (post_count.max(1) as f64);
        let r_intra_mean = r_intra_sum / (post_count.max(1) as f64);
        let r_inter_post = &r_inter_series[start_idx..];
        let r_inter = r_inter_post.iter().sum::<f64>() / (r_inter_post.len().max(1) as f64);

        let r_inter_at_hit = if let Some(hs) = hit_step {
            let win = ((0.05 / self.p.dt) as usize).max(1);
            let s0 = hs.saturating_sub(win);
            let s1 = (hs + 1).min(n_steps);
            let sl = &r_inter_series[s0..s1];
            sl.iter().sum::<f64>() / (sl.len().max(1) as f64)
        } else {
            let sl = &r_inter_series[last_10_start..n_steps];
            sl.iter().sum::<f64>() / (sl.len().max(1) as f64)
        };

        let lambda_attempt = estimate_lambda_autocorr(r_inter_post, self.p.dt, self.p.t_total);
        let omega_spread = omega_spread_sum / (omega_spread_count.max(1) as f64);

        let (hit, tau) = match hit_step {
            Some(hs) => (true, (hs as f64) * self.p.dt),
            None => (false, self.p.t_total),
        };

        let summary = TrialSummary {
            seed: self.p.seed,
            hit,
            tau,
            censored: !hit,
            r_global,
            r_inter,
            r_intra_mean,
            r_inter_at_hit,
            lambda_attempt,
            omega_spread,
        };
        (summary, phase_samples)
    }
}

/// Exact autocorrelation 1/e crossing attempt-rate estimator matching `estimate_attempt_rate` in Python.
pub fn estimate_lambda_autocorr(series: &[f64], dt: f64, t_total: f64) -> f64 {
    let n = series.len();
    if n < 4 {
        return 1.0 / t_total;
    }
    let mean = series.iter().sum::<f64>() / (n as f64);
    let centered: Vec<f64> = series.iter().map(|&v| v - mean).collect();
    let acf0: f64 = centered.iter().map(|&v| v * v).sum();
    let denom = acf0 + 1e-12;
    let threshold = (-1.0_f64).exp();

    let mut tau_mix_steps = 0usize;
    for lag in 1..n {
        let mut dot = 0.0;
        let lim = n - lag;
        for i in 0..lim {
            dot += centered[i] * centered[i + lag];
        }
        if dot / denom < threshold {
            tau_mix_steps = lag;
            break;
        }
    }
    if tau_mix_steps == 0 {
        tau_mix_steps = n / 2;
    }
    let tau_mix = (tau_mix_steps as f64) * dt;
    if tau_mix > 0.0 {
        1.0 / tau_mix
    } else {
        1.0 / t_total
    }
}

/// Utility check for unit tests: verify `mean_resultant` and `wrap_angle` stay bounded.
#[allow(dead_code)]
pub fn check_phase_bounds(theta: &[f64]) -> bool {
    let (r, psi) = mean_resultant(theta);
    theta.iter().all(|x| x.is_finite() && *x >= 0.0 && *x < 2.0 * PI)
        && r.is_finite()
        && r >= 0.0
        && r <= 1.0 + 1e-12
        && psi.is_finite()
}
