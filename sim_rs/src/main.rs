mod assays;
mod kuramoto;
mod math;
mod rng;

use std::env;
use std::fs;
use std::path::PathBuf;

fn arg_str<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    let prefix = format!("{key}=");
    for a in args {
        if let Some(v) = a.strip_prefix(&prefix) {
            return Some(v);
        }
    }
    None
}

fn arg_usize(args: &[String], key: &str, default: usize) -> usize {
    arg_str(args, key)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    let rest = if args.len() > 2 { &args[2..] } else { &args[0..0] };
    let threads = arg_usize(rest, "threads", 6);
    let out = PathBuf::from(arg_str(rest, "out").unwrap_or("../results"));
    fs::create_dir_all(&out).expect("create results dir");

    match cmd {
        "analytical" => {
            let json = assays::run_analytical_tables();
            fs::write(out.join("analytical_tables.json"), json).unwrap();
        }
        "fig1" => {
            let json = assays::run_fig1_topology(threads);
            fs::write(out.join("fig1_topology.json"), json).unwrap();
        }
        "fig2" => {
            let json = assays::run_fig2_conditional_exp(threads);
            fs::write(out.join("fig2_conditional_exp.json"), json).unwrap();
        }
        "supplementary" => {
            let json = assays::run_supplementary(threads);
            fs::write(out.join("supplementary_tests.json"), json).unwrap();
        }
        "all" => {
            fs::write(out.join("analytical_tables.json"), assays::run_analytical_tables()).unwrap();
            fs::write(out.join("fig1_topology.json"), assays::run_fig1_topology(threads)).unwrap();
            fs::write(out.join("fig2_conditional_exp.json"), assays::run_fig2_conditional_exp(threads)).unwrap();
            fs::write(out.join("supplementary_tests.json"), assays::run_supplementary(threads)).unwrap();
        }
        _ => {
            eprintln!("usage: coherence_time_sim [all|analytical|fig1|fig2|supplementary] [threads=6] [out=../results]");
            std::process::exit(1);
        }
    }
}

/// Engine tests ONLY: finite values, exact replay from a seed, mathematical identities,
/// coupling-sum equivalence, conservation under zero coupling/noise, and solver invariants.
/// Never asserts any empirical thesis of the paper.
#[cfg(test)]
mod tests {
    use super::kuramoto::*;
    use super::math::*;
    use super::rng::Rng;
    use std::f64::consts::PI;

    #[test]
    fn rng_is_deterministic_and_bounded() {
        let mut r1 = Rng::new(42);
        let mut r2 = Rng::new(42);
        for _ in 0..1000 {
            let u1 = r1.next_f64();
            let u2 = r2.next_f64();
            assert_eq!(u1, u2);
            assert!(u1 >= 0.0 && u1 < 1.0);
            let n1 = r1.normal();
            let n2 = r2.normal();
            assert_eq!(n1, n2);
            assert!(n1.is_finite());
        }
    }

    #[test]
    fn bessel_ratio_and_p1_identities() {
        assert!((bessel_i0_scaled(0.0) - 1.0).abs() < 1e-14);
        assert!(bessel_i1_scaled(0.0).abs() < 1e-14);
        // Round-trip r -> kappa -> I1/I0 across small, medium, and large kappa
        for &k in &[0.05, 0.5, 2.0, 5.0, 15.0, 34.0, 36.0, 45.0] {
            let r = bessel_ratio(k);
            assert!(r > 0.0 && r < 1.0);
            let k_back = r_to_kappa(r, 100.0);
            assert!((k - k_back).abs() < 1e-10, "k={k}, r={r}, k_back={k_back}");
        }
        // Uniform limit and sanity check p1(pi, kappa) >= 0.5
        assert!((compute_p1(PI / 2.0, 0.0) - 0.25).abs() < 1e-14);
        assert!((compute_p1(PI, 0.0) - 0.5).abs() < 1e-14);
        assert!(compute_p1(PI, 2.0) > 0.5);
        assert!((compute_p1(2.0 * PI, 3.0) - 1.0).abs() < 1e-14);
    }

    #[test]
    fn fast_on_coupling_matches_naive_on2_exactly() {
        for topo in [Topology::AllToAll, Topology::Modular, Topology::Sparse] {
            let mut p = SimParams::fig1_base(topo);
            p.n = 37;
            p.m = 5;
            p.sigma = 0.0;
            p.seed = 123;
            let mut net = KuramotoNetwork::new(p);
            let theta = net.theta0.clone();
            let naive_drift = net.coupling_drift_naive(&theta);

            let mut next = vec![0.0; net.p.n];
            let mut cos_buf = vec![0.0; net.p.n];
            let mut sin_buf = vec![0.0; net.p.n];
            let mut mod_c = vec![0.0; net.p.m];
            let mut mod_s = vec![0.0; net.p.m];
            net.step_into(&theta, &mut next, &mut cos_buf, &mut sin_buf, &mut mod_c, &mut mod_s);

            for i in 0..net.p.n {
                let expected = (theta[i] + naive_drift[i] * net.p.dt).rem_euclid(2.0 * PI);
                let diff = wrap_angle(next[i] - expected).abs();
                assert!(diff < 1e-12, "topo={:?} i={i} diff={diff}", topo);
            }
        }
    }

    #[test]
    fn kuramoto_stays_finite_and_replays_bit_identically() {
        for topo in [Topology::Modular, Topology::AllToAll, Topology::Sparse] {
            let mut p = SimParams::fig1_base(topo);
            p.n = 40;
            p.m = 4;
            p.t_total = 5.0;
            p.seed = 77;
            let mut n1 = KuramotoNetwork::new(p.clone());
            let mut n2 = KuramotoNetwork::new(p);
            let (s1, _) = n1.run_trial(None);
            let (s2, _) = n2.run_trial(None);

            assert_eq!(s1.hit, s2.hit);
            assert_eq!(s1.tau.to_bits(), s2.tau.to_bits());
            assert_eq!(s1.r_global.to_bits(), s2.r_global.to_bits());
            assert_eq!(s1.r_inter.to_bits(), s2.r_inter.to_bits());
            assert_eq!(s1.lambda_attempt.to_bits(), s2.lambda_attempt.to_bits());

            assert!(s1.r_global.is_finite() && s1.r_global >= 0.0 && s1.r_global <= 1.0 + 1e-12);
            assert!(s1.r_inter.is_finite() && s1.r_inter >= 0.0 && s1.r_inter <= 1.0 + 1e-12);
            assert!(s1.r_intra_mean.is_finite() && s1.r_intra_mean >= 0.0 && s1.r_intra_mean <= 1.0 + 1e-12);
            assert!(s1.lambda_attempt.is_finite() && s1.lambda_attempt > 0.0);
        }
    }

    #[test]
    fn zero_coupling_zero_noise_exact_phase_evolution() {
        let mut p = SimParams::fig1_base(Topology::Modular);
        p.n = 12;
        p.m = 3;
        p.k = 0.0;
        p.sigma = 0.0;
        p.dt = 0.01;
        p.seed = 9;
        let mut net = KuramotoNetwork::new(p);
        let mut theta = net.theta0.clone();
        let mut next = vec![0.0; net.p.n];
        let mut cos_buf = vec![0.0; net.p.n];
        let mut sin_buf = vec![0.0; net.p.n];
        let mut mod_c = vec![0.0; net.p.m];
        let mut mod_s = vec![0.0; net.p.m];
        let steps = 500;
        for _ in 0..steps {
            net.step_into(&theta, &mut next, &mut cos_buf, &mut sin_buf, &mut mod_c, &mut mod_s);
            std::mem::swap(&mut theta, &mut next);
        }
        assert!(check_phase_bounds(&theta));
        let t_end = (steps as f64) * net.p.dt;
        for i in 0..net.p.n {
            let exact = (net.theta0[i] + net.omega[i] * t_end).rem_euclid(2.0 * PI);
            assert!(wrap_angle(theta[i] - exact).abs() < 1e-11);
        }
    }

    #[test]
    fn kaplan_meier_matches_known_censored_dataset() {
        // Events at t=1,3,5; right-censored at t=2,4,6
        // At t=1: S = 5/6; t=2 (cens): at_risk 5->4; t=3: S = (5/6)*(3/4) = 5/8 = 0.625;
        // t=4 (cens): at_risk 3->2; t=5: S = (5/8)*(1/2) = 5/16 = 0.3125 <= 0.5 -> median = 5.0
        let durs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let evs = [true, false, true, false, true, false];
        let km = kaplan_meier(&durs, &evs);
        assert_eq!(km.median, 5.0);
        assert_eq!(km.q25, 3.0);
        assert!(km.q75.is_nan());
    }

    #[test]
    fn jacobi_eigensolver_preserves_trace_and_frobenius_norm() {
        let mat = vec![
            vec![4.0, 1.2, -0.5, 0.3],
            vec![1.2, 2.5, 0.8, -0.4],
            vec![-0.5, 0.8, 3.1, 0.9],
            vec![0.3, -0.4, 0.9, 1.7],
        ];
        let eigs = symmetric_eigenvalues(&mat);
        let tr: f64 = (0..4).map(|i| mat[i][i]).sum();
        let tr_eigs: f64 = eigs.iter().sum();
        assert!((tr - tr_eigs).abs() < 1e-11);

        let mut frob2 = 0.0;
        for i in 0..4 {
            for j in 0..4 {
                frob2 += mat[i][j] * mat[i][j];
            }
        }
        let eig2: f64 = eigs.iter().map(|e| e * e).sum();
        assert!((frob2 - eig2).abs() < 1e-11);
    }
}
