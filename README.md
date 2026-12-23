# Coherence Time in Biological Oscillator Assemblies Bounds the Rate of State Registration

**[Read the 2027 working edition · PDF](2027-edition/coherence_time_2027.pdf)** · [Proof guide and reproduction](2027-edition/) · [2026 edition](2026-edition/) · [Journal article](https://doi.org/10.1016/j.biosystems.2026.105755)

**Work in progress:** what this line of work is growing into is in the [Workshop](https://github.com/todd866/workshop).

When does a biological clock tick? Three populations can keep oscillating while a fourth waits for the right relationship between them. The new edition asks how many relationships a receiver can use by a deadline and what it costs to keep trying.

At three independent binary constraints, eight fresh opportunities give a **65.6%** chance of a hit. Reading one frozen draw eight times gives **12.5%**. Every individual reading has the same distribution in both cases. The difference comes from how the population changes between readings.

The [Lean proofs](formal/) establish the deadline and resource inequalities under specified assumptions. A reversible example also shows why the cost of obtaining a record and the cost of keeping it need separate arguments. The published article remains the version of record.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

## The model in the journal article

The original model treats successful coordination as a rare event. With a fixed opportunity rate and a product approximation for target probability, its characteristic wait is

$$\tau_{\text{coh}} = \frac{1}{\lambda_{\text{attempt}}} \cdot p_1(\varepsilon, \kappa(r))^{-\alpha(M-1)}$$

where *M* is coordination depth, *r* is inter-module coherence, *p*&#8321; is single-variable alignment probability under von Mises closure, *alpha* is effective independence (topology-dependent), and *lambda*_attempt is the phase exploration rate. The exponent is (*M*-1), not *M*, because alignment is rotationally invariant.

## What changed after publication

- The [numerical audit](FORMAL.md) documents sensitivity to censoring, coupling and trial count. The modular network fit changed from an exponent of 0.560 at 20 trials per setting to 0.899 at 100 in the Rust reanalysis.
- Narrowing the example phase window to π/3 gives **162.88 ms**, correcting 105 ms. These numbers illustrate the model. They are not measured neural latencies.
- The 2027 edition distinguishes the number of oscillators, the effective number of covariance modes and the number of constraints a receiver needs. It leaves open how a living system acquires its own registration rule.

## Running Simulations

```bash
cd simulations
python3 kuramoto_coherence_time.py       # Main Kuramoto validation (all topologies)
python3 generate_combined_figure.py      # Generate Figure 1 (topology comparison)
python3 generate_new_figures.py          # Generate Figures 2-3 (D_eff scaling, pharmacological space)
python3 supplementary_analyses.py        # Supplementary validation figures
```

## Paper

**Coherence Time in Biological Oscillator Assemblies Bounds the Rate of State Registration**

Todd, I. (2026). *BioSystems*. [doi:10.1016/j.biosystems.2026.105755](https://doi.org/10.1016/j.biosystems.2026.105755)

## Citation

```bibtex
@article{todd2026coherence,
  author  = {Todd, Ian},
  title   = {Coherence Time in Biological Oscillator Assemblies Bounds the Rate of State Registration},
  journal = {BioSystems},
  volume  = {263},
  pages   = {105755},
  year    = {2026},
  doi     = {10.1016/j.biosystems.2026.105755}
}
```

## License

MIT License
