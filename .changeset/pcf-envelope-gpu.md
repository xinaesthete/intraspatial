---
"intraspatial": minor
---

Cross-PCF significance envelopes for every ordered type pair on the GPU (`crossPCFMatrixEnvelopeGpu`,
and `crossPCFEnvelopeGpu` for one pair), with Benjamini–Hochberg q-values across pairs. The shift null
now runs on any window: `shift: { edge: "erode", maxShift }` (in `crossPCFEnvelope` too) shifts B by at
most `maxShift` without wrapping and measures both the observed and null curves only on the part of
the region at least `maxShift` from its edge. The result's `window` says what was tested and carries
the caveat for display. New `erodeDomain`, `dilateDomain`, `domainToMask` and an n-dimensional
world-unit distance transform `edtWorld`. `globalRankEnvelope` ranks by sorting (same results, much
faster with many simulations).
