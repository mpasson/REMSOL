# Benchmarks

These notebooks compare REMSOL's adaptive complex-mode search with published
planar-waveguide benchmarks. Every solver call deliberately omits `re_range` and
`im_range`: the examples exercise the same untuned defaults available to users.

The comparisons cover two difficult regimes:

- {doc}`w_guide` reproduces a weakly radiating pole of a symmetric W-guide with
  outgoing boundaries on both sides.
- {doc}`arrow` reproduces five modes of an asymmetric antiresonant reflecting
  optical waveguide (ARROW), spanning more than five orders of magnitude in
  leakage. This includes closely spaced roots and an ultraweak mode with
  $|\operatorname{Im}(n_\mathrm{eff})| \approx 5\times10^{-8}$.

REMSOL holds the real vacuum wavenumber $k_0=2\pi/\lambda$ fixed and solves for
complex propagation constant $\beta=k_0n_\mathrm{eff}$. Some papers use the
opposite longitudinal phasor convention, which conjugates the reported effective
index. Each notebook states the sign conversion used in its comparison.

The numerical checks in these notebooks are also covered by the automated test
suite, so changes to the adaptive search are checked against the literature during
continuous integration.
