use std::f64::consts::PI;

/// Wrap angle to (-π, π].
pub fn wrap_angle(x: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let mut y = (x + PI).rem_euclid(two_pi) - PI;
    if y <= -PI {
        y += two_pi;
    }
    y
}

/// Mean resultant length `r` and circular mean phase `psi` for a slice of angles.
pub fn mean_resultant(theta: &[f64]) -> (f64, f64) {
    let n = theta.len() as f64;
    if n == 0.0 {
        return (0.0, 0.0);
    }
    let mut c = 0.0;
    let mut s = 0.0;
    for &th in theta {
        let (sn, cs) = th.sin_cos();
        c += cs;
        s += sn;
    }
    c /= n;
    s /= n;
    (c.hypot(s), s.atan2(c))
}

/// Exponentially scaled modified Bessel function `e^{-x} I_0(x)` for `x >= 0`.
/// Avoids overflow for large `x` while maintaining ~1e-15 relative accuracy everywhere.
pub fn bessel_i0_scaled(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 35.0 {
        // Direct power series: I_0(x) = sum_{k=0}^inf (x^2 / 4)^k / (k!)^2
        let y = 0.25 * ax * ax;
        let mut term = 1.0_f64;
        let mut sum = 1.0_f64;
        for k in 1..200 {
            let kf = k as f64;
            term *= y / (kf * kf);
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        sum * (-ax).exp()
    } else {
        // Hankel asymptotic expansion for e^{-x} I_0(x):
        // (1 / sqrt(2πx)) * sum_{k=0} ((2k-1)!!)^2 / (k! (8x)^k)
        let inv8x = 1.0 / (8.0 * ax);
        let mut sum = 1.0_f64;
        let mut term = 1.0_f64;
        for k in 1..25 {
            let m = (2 * k - 1) as f64;
            let next = term * (m * m) * inv8x / (k as f64);
            if next.abs() > term.abs() {
                break;
            }
            term = next;
            sum += term;
            if term.abs() <= sum * 1e-16 {
                break;
            }
        }
        sum / (2.0 * PI * ax).sqrt()
    }
}

/// Exponentially scaled modified Bessel function `e^{-x} I_1(x)` for `x >= 0`.
pub fn bessel_i1_scaled(x: f64) -> f64 {
    let ax = x.abs();
    if ax == 0.0 {
        return 0.0;
    }
    let val = if ax < 35.0 {
        // I_1(x) = (x/2) * sum_{k=0}^inf (x^2 / 4)^k / (k! (k+1)!)
        let y = 0.25 * ax * ax;
        let mut term = 0.5 * ax;
        let mut sum = term;
        for k in 1..200 {
            let kf = k as f64;
            term *= y / (kf * (kf + 1.0));
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        sum * (-ax).exp()
    } else {
        // Hankel asymptotic expansion for e^{-x} I_1(x):
        // (1 / sqrt(2πx)) * sum_{k=0} (-1)^k * prod_{j=1}^k (4 - (2j-1)^2) / (k! (8x)^k)
        let inv8x = 1.0 / (8.0 * ax);
        let mut sum = 1.0_f64;
        let mut term = 1.0_f64;
        for k in 1..25 {
            let m = (2 * k - 1) as f64;
            let next = -term * (4.0 - m * m) * inv8x / (k as f64);
            if next.abs() > term.abs() {
                break;
            }
            term = next;
            sum += term;
            if term.abs() <= sum * 1e-16 {
                break;
            }
        }
        sum / (2.0 * PI * ax).sqrt()
    };
    if x < 0.0 { -val } else { val }
}

/// Ratio `A(κ) = I_1(κ) / I_0(κ)` (mean resultant length of von Mises(κ)).
pub fn bessel_ratio(kappa: f64) -> f64 {
    bessel_i1_scaled(kappa) / bessel_i0_scaled(kappa)
}

/// Invert `r = I_1(κ) / I_0(κ)` to find von Mises concentration `κ`.
/// Matches `r_to_kappa` in `kuramoto_coherence_time.py` with `max_kappa = 50.0` (or custom cap).
pub fn r_to_kappa(r: f64, max_kappa: f64) -> f64 {
    if r <= 0.0 {
        return 0.0;
    }
    if r >= 1.0 {
        return max_kappa;
    }
    if bessel_ratio(max_kappa) <= r {
        return max_kappa;
    }
    // Bisection on [0, max_kappa] (A(κ) is strictly increasing and concave on [0, ∞))
    let mut lo = 0.0_f64;
    let mut hi = max_kappa;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if bessel_ratio(mid) < r {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-14 * (1.0 + mid) {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// Exact numerical integral for single-variable von Mises window probability:
/// `p1(ε, κ) = ∫_{-ε/2}^{ε/2} exp(κ cos θ) / (2π I_0(κ)) dθ`
/// Computed via exponentially scaled integrand `exp(κ (cos θ - 1)) / (2π e^{-κ} I_0(κ))`
/// using composite Simpson's rule with 512 subintervals (error < 1e-14).
pub fn compute_p1(epsilon: f64, kappa: f64) -> f64 {
    if epsilon <= 0.0 {
        return 0.0;
    }
    if epsilon >= 2.0 * PI {
        return 1.0;
    }
    if kappa < 1e-10 {
        return epsilon / (2.0 * PI);
    }
    let half = 0.5 * epsilon;
    let n = 512usize; // even
    let h = half / (n as f64); // integrate on [0, ε/2] and double by symmetry
    let f = |theta: f64| (kappa * (theta.cos() - 1.0)).exp();
    let mut sum = f(0.0) + f(half);
    for i in 1..n {
        let th = (i as f64) * h;
        let w = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += w * f(th);
    }
    let integral_pos = sum * (h / 3.0);
    let integral_full = 2.0 * integral_pos;
    let norm = 2.0 * PI * bessel_i0_scaled(kappa);
    (integral_full / norm).clamp(0.0, 1.0)
}

/// Small-ε approximation from §2.1: `p1 ≈ ε e^κ / (2π I_0(κ)) = ε / (2π e^{-κ} I_0(κ))`.
pub fn compute_p1_small_eps(epsilon: f64, kappa: f64) -> f64 {
    epsilon / (2.0 * PI * bessel_i0_scaled(kappa))
}

/// Compound-symmetry participation ratio `D_eff(N, r)` from Figure 3 caption.
pub fn deff_compound(n: f64, r: f64) -> f64 {
    let r2 = r * r;
    let denom = (1.0 + r2 * (n - 1.0)).powi(2) + (n - 1.0) * (1.0 - r2).powi(2);
    (n * n) / denom
}

/// Kaplan-Meier survival estimate for right-censored observations.
#[derive(Debug, Clone)]
pub struct KmSummary {
    pub median: f64,
    pub q25: f64,
    pub q75: f64,
}

/// Exact product-limit Kaplan-Meier estimator matching `lifelines.KaplanMeierFitter`.
/// Returns `f64::INFINITY` for median when survival never reaches `<= 0.5`, and `f64::NAN`
/// for quartiles not reached (matching `kuramoto_coherence_time.py`).
pub fn kaplan_meier(durations: &[f64], events: &[bool]) -> KmSummary {
    let n = durations.len();
    if n == 0 {
        return KmSummary {
            median: f64::NAN,
            q25: f64::NAN,
            q75: f64::NAN,
        };
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| durations[a].total_cmp(&durations[b]));

    let mut surv = 1.0_f64;
    let mut at_risk = n;
    let mut times: Vec<f64> = vec![0.0];
    let mut svals: Vec<f64> = vec![1.0];

    let mut i = 0usize;
    while i < n {
        let t = durations[idx[i]];
        let mut d = 0usize;
        let mut c = 0usize;
        while i < n && durations[idx[i]] == t {
            if events[idx[i]] {
                d += 1;
            } else {
                c += 1;
            }
            i += 1;
        }
        if d > 0 {
            surv *= 1.0 - (d as f64) / (at_risk as f64);
        }
        times.push(t);
        svals.push(surv);
        at_risk -= d + c;
    }

    let quantile = |target_surv: f64, inf_on_miss: bool| -> f64 {
        for (k, &s) in svals.iter().enumerate() {
            if s <= target_surv + 1e-12 {
                return times[k];
            }
        }
        if inf_on_miss { f64::INFINITY } else { f64::NAN }
    };

    KmSummary {
        median: quantile(0.5, true),
        q25: quantile(0.75, false),
        q75: quantile(0.25, false),
    }
}

/// Simple median & quartiles on a non-empty slice of finite values (linear interpolation,
/// matching `numpy.percentile`).
pub fn percentiles(vals: &[f64]) -> (f64, f64, f64) {
    if vals.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        let pos = p * ((s.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        s[lo] * (1.0 - frac) + s[hi] * frac
    };
    (pct(0.25), pct(0.5), pct(0.75))
}

#[derive(Debug, Clone)]
pub struct OlsFit {
    pub slope: f64,
    pub intercept: f64,
    pub r2: f64,
    pub n: usize,
}

/// Ordinary least squares `y = slope * x + intercept` with `R^2`.
pub fn ols(x: &[f64], y: &[f64]) -> OlsFit {
    let n = x.len();
    if n < 2 || n != y.len() {
        return OlsFit {
            slope: f64::NAN,
            intercept: f64::NAN,
            r2: f64::NAN,
            n,
        };
    }
    let nf = n as f64;
    let mx = x.iter().sum::<f64>() / nf;
    let my = y.iter().sum::<f64>() / nf;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    if sxx < 1e-18 {
        return OlsFit {
            slope: f64::NAN,
            intercept: f64::NAN,
            r2: f64::NAN,
            n,
        };
    }
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let mut ss_res = 0.0;
    for i in 0..n {
        let err = y[i] - (slope * x[i] + intercept);
        ss_res += err * err;
    }
    let r2 = 1.0 - ss_res / (syy + 1e-12);
    OlsFit {
        slope,
        intercept,
        r2,
        n,
    }
}

/// Symmetric Jacobi eigensolver for small `m × m` covariance matrices.
/// Returns all eigenvalues sorted descending.
pub fn symmetric_eigenvalues(mat: &[Vec<f64>]) -> Vec<f64> {
    let m = mat.len();
    if m == 0 {
        return vec![];
    }
    let mut a = mat.to_vec();
    let max_iter = 100 * m * m;
    for _ in 0..max_iter {
        let mut p = 0usize;
        let mut q = 1usize.min(m - 1);
        let mut max_off = 0.0_f64;
        for i in 0..m {
            for j in (i + 1)..m {
                let v = a[i][j].abs();
                if v > max_off {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for k in 0..m {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
    }
    let mut eigs: Vec<f64> = (0..m).map(|i| a[i][i]).collect();
    eigs.sort_by(|x, y| y.total_cmp(x));
    eigs
}

/// One-sample Kolmogorov-Smirnov test of `samples` against `Exp(rate)` with asymptotic
/// Kolmogorov distribution p-value (matching `scipy.stats.kstest(..., 'expon')`).
pub fn ks_test_exponential(samples: &[f64], rate: f64) -> (f64, f64) {
    let n = samples.len();
    if n == 0 || !rate.is_finite() || rate <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let nf = n as f64;
    let mut d_max = 0.0_f64;
    for (i, &x) in s.iter().enumerate() {
        let cdf = 1.0 - (-rate * x).exp();
        let d_plus = ((i + 1) as f64 / nf - cdf).abs();
        let d_minus = (cdf - (i as f64) / nf).abs();
        d_max = d_max.max(d_plus).max(d_minus);
    }
    // Stephens' asymptotic formula with finite-sample correction
    let sqrtn = nf.sqrt();
    let en = sqrtn + 0.12 + 0.11 / sqrtn;
    let lam = en * d_max;
    let p = if lam < 1e-12 {
        1.0
    } else {
        let mut sum = 0.0;
        for k in 1..=100 {
            let kf = k as f64;
            let term = (-2.0 * kf * kf * lam * lam).exp();
            if k % 2 == 1 {
                sum += term;
            } else {
                sum -= term;
            }
            if term < 1e-15 {
                break;
            }
        }
        (2.0 * sum).clamp(0.0, 1.0)
    };
    (d_max, p)
}
