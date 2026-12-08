/- `#print axioms` for every theorem stated in the two spec files (lean-tqt-discharge-r1). -/
import TqtDecodeSpec
import TqtFusedGemvSpec

-- TqtDecodeSpec (core Lean)
#print axioms TqtDecodeSpec.window_lt
#print axioms TqtDecodeSpec.c2_low18
#print axioms TqtDecodeSpec.half_exponent_lo
#print axioms TqtDecodeSpec.half_exponent_hi
#print axioms TqtDecodeSpec.pair_finite
#print axioms TqtDecodeSpec.pair_bounds
#print axioms TqtDecodeSpec.pair_multiple_2m13
#print axioms TqtDecodeSpec.scale_finite_count
#print axioms TqtDecodeSpec.scale_nan_count
#print axioms TqtDecodeSpec.scale_product_exact
#print axioms TqtDecodeSpec.butterfly_exact_margin
-- TqtFusedGemvSpec (Mathlib)
#print axioms TqtFusedGemvSpec.dot_mulVec_eq_dot_transpose_mulVec
#print axioms TqtFusedGemvSpec.fused_duality
#print axioms TqtFusedGemvSpec.fused_duality_row
#print axioms TqtFusedGemvSpec.decoderButterfly_eq_sylvester
#print axioms TqtFusedGemvSpec.sylvester_transpose
#print axioms TqtFusedGemvSpec.sylvester_mul_self
#print axioms TqtFusedGemvSpec.decoder_duality
#print axioms TqtFusedGemvSpec.clamp1_finite
#print axioms TqtFusedGemvSpec.clamp1_bound
#print axioms TqtFusedGemvSpec.clamp1_id_of_finite
#print axioms TqtFusedGemvSpec.decode_partial_sums_lt
#print axioms TqtFusedGemvSpec.decode_entry_abs_le
#print axioms TqtFusedGemvSpec.fmaChain_error
