#ifndef QUANTIZATION_PARAMS_DEIT_H
#define QUANTIZATION_PARAMS_DEIT_H

// =============================================================================
// Per-layer INT8 quantization scale factors for DeiT-Tiny
// =============================================================================
//
// Derived from deit_tiny_ranges.json using symmetric INT8 quantization:
//   scale = max(|min|, |max|) / 127.0f
//
// This file is MORE COMPLETE than quantization_params.h (ViT-Tiny calibration):
//   - LayerNorm output activations are present (layernorm_before, layernorm_after,
//     vit.layernorm), enabling full scale_in coverage for:
//       * Q/K/V projections  : scale_in = LAYERX_LN_BEFORE_SCALE_ACT
//       * MLP fc1             : scale_in = LAYERX_LN_AFTER_SCALE_ACT
//       * MLP fc2             : scale_in = LAYERX_INTERMEDIATE_SCALE_ACT
//       * classifier          : scale_in = LAYERNORM_FINAL_SCALE_ACT
//   - attention.output.dense scale_in (attn context) is still not calibrated;
//     use LAYERX_ATTN_OUT_SCALE_ACT of the previous output as an approximation.
//
// LAYERNORM KERNEL:
//   layernorm_accel(X, gamma, beta, Y, M, D, eps, scale_out)
//     scale_out = LAYERX_LN_BEFORE_SCALE_ACT  (for layernorm_before)
//              or LAYERX_LN_AFTER_SCALE_ACT   (for layernorm_after)
//              or LAYERNORM_FINAL_SCALE_ACT    (for vit.layernorm)
//   scale_in cancels in normalization -- not needed by kernel.
//
// WARNING: Layers 8 and 9 have large LN_after output ranges
//   (layer 8: ~21.5, layer 9: ~19.9).  If MLP fc1 accuracy suffers at those
//   layers, consider fp16 fallback for fc1 at layers 8-9.
//
// =============================================================================

#define CAL_SCALE(absmax)  ((absmax) / 127.0f)

// ===========================================================================
// Patch embedding projection
// ===========================================================================
// Weight: min=-0.2961, max=0.2585
#define DEIT_PATCH_EMBED_SCALE_W        CAL_SCALE(0.29608f)
// Activation output: min=-4.873, max=4.635
#define DEIT_PATCH_EMBED_SCALE_ACT      CAL_SCALE(4.87261f)

// ===========================================================================
// Encoder Layer 0
// ===========================================================================
// --- Weight scales ---
#define DEIT_LAYER0_QUERY_SCALE_W          CAL_SCALE(0.47610f)
#define DEIT_LAYER0_KEY_SCALE_W            CAL_SCALE(0.42766f)
#define DEIT_LAYER0_VALUE_SCALE_W          CAL_SCALE(0.55490f)
#define DEIT_LAYER0_ATTN_OUT_SCALE_W       CAL_SCALE(0.38661f)
#define DEIT_LAYER0_FC1_SCALE_W            CAL_SCALE(0.55967f)
#define DEIT_LAYER0_FC2_SCALE_W            CAL_SCALE(0.43223f)
#define DEIT_LAYER0_LN_BEFORE_GAMMA_SCALE_W  CAL_SCALE(1.78001f)
#define DEIT_LAYER0_LN_AFTER_GAMMA_SCALE_W   CAL_SCALE(2.62861f)
// --- Activation output scales ---
#define DEIT_LAYER0_LN_BEFORE_SCALE_ACT    CAL_SCALE(10.44425f)   // -> scale_in for Q/K/V
#define DEIT_LAYER0_QUERY_SCALE_ACT        CAL_SCALE(5.55144f)
#define DEIT_LAYER0_KEY_SCALE_ACT          CAL_SCALE(5.33100f)
#define DEIT_LAYER0_VALUE_SCALE_ACT        CAL_SCALE(7.81845f)
#define DEIT_LAYER0_ATTN_OUT_SCALE_ACT     CAL_SCALE(3.97455f)
#define DEIT_LAYER0_LN_AFTER_SCALE_ACT     CAL_SCALE(14.28212f)   // -> scale_in for fc1
#define DEIT_LAYER0_INTERMEDIATE_SCALE_ACT CAL_SCALE(9.77459f)    // -> scale_in for fc2
#define DEIT_LAYER0_OUTPUT_SCALE_ACT       CAL_SCALE(4.10181f)

// ===========================================================================
// Encoder Layer 1
// ===========================================================================
#define DEIT_LAYER1_QUERY_SCALE_W          CAL_SCALE(0.50506f)
#define DEIT_LAYER1_KEY_SCALE_W            CAL_SCALE(0.67787f)
#define DEIT_LAYER1_VALUE_SCALE_W          CAL_SCALE(0.29422f)
#define DEIT_LAYER1_ATTN_OUT_SCALE_W       CAL_SCALE(0.31683f)
#define DEIT_LAYER1_FC1_SCALE_W            CAL_SCALE(0.47727f)
#define DEIT_LAYER1_FC2_SCALE_W            CAL_SCALE(0.42369f)
#define DEIT_LAYER1_LN_BEFORE_GAMMA_SCALE_W  CAL_SCALE(1.40614f)
#define DEIT_LAYER1_LN_AFTER_GAMMA_SCALE_W   CAL_SCALE(1.74317f)
#define DEIT_LAYER1_LN_BEFORE_SCALE_ACT    CAL_SCALE(6.35085f)
#define DEIT_LAYER1_QUERY_SCALE_ACT        CAL_SCALE(6.34731f)
#define DEIT_LAYER1_KEY_SCALE_ACT          CAL_SCALE(6.00952f)
#define DEIT_LAYER1_VALUE_SCALE_ACT        CAL_SCALE(5.11860f)
#define DEIT_LAYER1_ATTN_OUT_SCALE_ACT     CAL_SCALE(2.72482f)
#define DEIT_LAYER1_LN_AFTER_SCALE_ACT     CAL_SCALE(6.45421f)
#define DEIT_LAYER1_INTERMEDIATE_SCALE_ACT CAL_SCALE(6.89968f)
#define DEIT_LAYER1_OUTPUT_SCALE_ACT       CAL_SCALE(2.67648f)

// ===========================================================================
// Encoder Layer 2
// ===========================================================================
#define DEIT_LAYER2_QUERY_SCALE_W          CAL_SCALE(0.35098f)
#define DEIT_LAYER2_KEY_SCALE_W            CAL_SCALE(0.44604f)
#define DEIT_LAYER2_VALUE_SCALE_W          CAL_SCALE(0.25830f)
#define DEIT_LAYER2_ATTN_OUT_SCALE_W       CAL_SCALE(0.21821f)
#define DEIT_LAYER2_FC1_SCALE_W            CAL_SCALE(0.46472f)
#define DEIT_LAYER2_FC2_SCALE_W            CAL_SCALE(0.53708f)
#define DEIT_LAYER2_LN_BEFORE_GAMMA_SCALE_W  CAL_SCALE(1.39244f)
#define DEIT_LAYER2_LN_AFTER_GAMMA_SCALE_W   CAL_SCALE(1.83978f)
#define DEIT_LAYER2_LN_BEFORE_SCALE_ACT    CAL_SCALE(8.40420f)
#define DEIT_LAYER2_QUERY_SCALE_ACT        CAL_SCALE(6.79112f)
#define DEIT_LAYER2_KEY_SCALE_ACT          CAL_SCALE(6.98307f)
#define DEIT_LAYER2_VALUE_SCALE_ACT        CAL_SCALE(3.61902f)
#define DEIT_LAYER2_ATTN_OUT_SCALE_ACT     CAL_SCALE(2.04926f)
#define DEIT_LAYER2_LN_AFTER_SCALE_ACT     CAL_SCALE(5.69117f)
#define DEIT_LAYER2_INTERMEDIATE_SCALE_ACT CAL_SCALE(6.92323f)
#define DEIT_LAYER2_OUTPUT_SCALE_ACT       CAL_SCALE(1.60662f)

// ===========================================================================
// Encoder Layer 3
// ===========================================================================
#define DEIT_LAYER3_QUERY_SCALE_W          CAL_SCALE(0.32477f)
#define DEIT_LAYER3_KEY_SCALE_W            CAL_SCALE(0.41899f)
#define DEIT_LAYER3_VALUE_SCALE_W          CAL_SCALE(0.25857f)
#define DEIT_LAYER3_ATTN_OUT_SCALE_W       CAL_SCALE(0.38876f)
#define DEIT_LAYER3_FC1_SCALE_W            CAL_SCALE(0.35208f)
#define DEIT_LAYER3_FC2_SCALE_W            CAL_SCALE(0.57762f)
#define DEIT_LAYER3_LN_BEFORE_GAMMA_SCALE_W  CAL_SCALE(1.66580f)
#define DEIT_LAYER3_LN_AFTER_GAMMA_SCALE_W   CAL_SCALE(1.58481f)
#define DEIT_LAYER3_LN_BEFORE_SCALE_ACT    CAL_SCALE(7.09472f)
#define DEIT_LAYER3_QUERY_SCALE_ACT        CAL_SCALE(5.79627f)
#define DEIT_LAYER3_KEY_SCALE_ACT          CAL_SCALE(6.14542f)
#define DEIT_LAYER3_VALUE_SCALE_ACT        CAL_SCALE(4.34213f)
#define DEIT_LAYER3_ATTN_OUT_SCALE_ACT     CAL_SCALE(1.38227f)
#define DEIT_LAYER3_LN_AFTER_SCALE_ACT     CAL_SCALE(8.45679f)
#define DEIT_LAYER3_INTERMEDIATE_SCALE_ACT CAL_SCALE(7.34457f)
#define DEIT_LAYER3_OUTPUT_SCALE_ACT       CAL_SCALE(1.61967f)

// ===========================================================================
// Encoder Layer 4
// ===========================================================================
#define DEIT_LAYER4_QUERY_SCALE_W          CAL_SCALE(0.25618f)
#define DEIT_LAYER4_KEY_SCALE_W            CAL_SCALE(0.31426f)
#define DEIT_LAYER4_VALUE_SCALE_W          CAL_SCALE(0.22620f)
#define DEIT_LAYER4_ATTN_OUT_SCALE_W       CAL_SCALE(0.23210f)
#define DEIT_LAYER4_FC1_SCALE_W            CAL_SCALE(0.32642f)
#define DEIT_LAYER4_FC2_SCALE_W            CAL_SCALE(0.35386f)
#define DEIT_LAYER4_LN_BEFORE_GAMMA_SCALE_W  CAL_SCALE(1.66877f)
#define DEIT_LAYER4_LN_AFTER_GAMMA_SCALE_W   CAL_SCALE(1.58407f)
#define DEIT_LAYER4_LN_BEFORE_SCALE_ACT    CAL_SCALE(7.86588f)
#define DEIT_LAYER4_QUERY_SCALE_ACT        CAL_SCALE(5.26657f)
#define DEIT_LAYER4_KEY_SCALE_ACT          CAL_SCALE(4.81312f)
#define DEIT_LAYER4_VALUE_SCALE_ACT        CAL_SCALE(4.50701f)
#define DEIT_LAYER4_ATTN_OUT_SCALE_ACT     CAL_SCALE(1.33645f)
#define DEIT_LAYER4_LN_AFTER_SCALE_ACT     CAL_SCALE(10.39563f)
#define DEIT_LAYER4_INTERMEDIATE_SCALE_ACT CAL_SCALE(8.69066f)
#define DEIT_LAYER4_OUTPUT_SCALE_ACT       CAL_SCALE(1.87221f)

// ===========================================================================
// Encoder Layer 5
// ===========================================================================
#define DEIT_LAYER5_QUERY_SCALE_W          CAL_SCALE(0.28999f)
#define DEIT_LAYER5_KEY_SCALE_W            CAL_SCALE(0.34160f)
#define DEIT_LAYER5_VALUE_SCALE_W          CAL_SCALE(0.22434f)
#define DEIT_LAYER5_ATTN_OUT_SCALE_W       CAL_SCALE(0.24367f)
#define DEIT_LAYER5_FC1_SCALE_W            CAL_SCALE(0.38280f)
#define DEIT_LAYER5_FC2_SCALE_W            CAL_SCALE(0.51288f)
#define DEIT_LAYER5_LN_BEFORE_GAMMA_SCALE_W  CAL_SCALE(1.56902f)
#define DEIT_LAYER5_LN_AFTER_GAMMA_SCALE_W   CAL_SCALE(1.57260f)
#define DEIT_LAYER5_LN_BEFORE_SCALE_ACT    CAL_SCALE(7.05968f)
#define DEIT_LAYER5_QUERY_SCALE_ACT        CAL_SCALE(4.88353f)
#define DEIT_LAYER5_KEY_SCALE_ACT          CAL_SCALE(4.90435f)
#define DEIT_LAYER5_VALUE_SCALE_ACT        CAL_SCALE(4.24774f)
#define DEIT_LAYER5_ATTN_OUT_SCALE_ACT     CAL_SCALE(1.47217f)
#define DEIT_LAYER5_LN_AFTER_SCALE_ACT     CAL_SCALE(11.72101f)
#define DEIT_LAYER5_INTERMEDIATE_SCALE_ACT CAL_SCALE(8.50104f)
#define DEIT_LAYER5_OUTPUT_SCALE_ACT       CAL_SCALE(3.69191f)

// ===========================================================================
// Encoder Layer 6
// ===========================================================================
#define DEIT_LAYER6_QUERY_SCALE_W          CAL_SCALE(0.24692f)
#define DEIT_LAYER6_KEY_SCALE_W            CAL_SCALE(0.31822f)
#define DEIT_LAYER6_VALUE_SCALE_W          CAL_SCALE(0.26043f)
#define DEIT_LAYER6_ATTN_OUT_SCALE_W       CAL_SCALE(0.25522f)
#define DEIT_LAYER6_FC1_SCALE_W            CAL_SCALE(0.36749f)
#define DEIT_LAYER6_FC2_SCALE_W            CAL_SCALE(0.51748f)
#define DEIT_LAYER6_LN_BEFORE_GAMMA_SCALE_W  CAL_SCALE(1.43010f)
#define DEIT_LAYER6_LN_AFTER_GAMMA_SCALE_W   CAL_SCALE(1.75848f)
#define DEIT_LAYER6_LN_BEFORE_SCALE_ACT    CAL_SCALE(7.75154f)
#define DEIT_LAYER6_QUERY_SCALE_ACT        CAL_SCALE(5.20366f)
#define DEIT_LAYER6_KEY_SCALE_ACT          CAL_SCALE(5.15899f)
#define DEIT_LAYER6_VALUE_SCALE_ACT        CAL_SCALE(4.90486f)
#define DEIT_LAYER6_ATTN_OUT_SCALE_ACT     CAL_SCALE(2.87679f)
#define DEIT_LAYER6_LN_AFTER_SCALE_ACT     CAL_SCALE(12.16715f)
#define DEIT_LAYER6_INTERMEDIATE_SCALE_ACT CAL_SCALE(7.43044f)
#define DEIT_LAYER6_OUTPUT_SCALE_ACT       CAL_SCALE(4.20333f)

// ===========================================================================
// Encoder Layer 7
// ===========================================================================
#define DEIT_LAYER7_QUERY_SCALE_W          CAL_SCALE(0.31027f)
#define DEIT_LAYER7_KEY_SCALE_W            CAL_SCALE(0.35369f)
#define DEIT_LAYER7_VALUE_SCALE_W          CAL_SCALE(0.22771f)
#define DEIT_LAYER7_ATTN_OUT_SCALE_W       CAL_SCALE(0.21178f)
#define DEIT_LAYER7_FC1_SCALE_W            CAL_SCALE(0.24950f)
#define DEIT_LAYER7_FC2_SCALE_W            CAL_SCALE(0.54625f)
#define DEIT_LAYER7_LN_BEFORE_GAMMA_SCALE_W  CAL_SCALE(1.39795f)
#define DEIT_LAYER7_LN_AFTER_GAMMA_SCALE_W   CAL_SCALE(2.11696f)
#define DEIT_LAYER7_LN_BEFORE_SCALE_ACT    CAL_SCALE(8.04206f)
#define DEIT_LAYER7_QUERY_SCALE_ACT        CAL_SCALE(5.64604f)
#define DEIT_LAYER7_KEY_SCALE_ACT          CAL_SCALE(4.90195f)
#define DEIT_LAYER7_VALUE_SCALE_ACT        CAL_SCALE(3.79246f)
#define DEIT_LAYER7_ATTN_OUT_SCALE_ACT     CAL_SCALE(1.71608f)
#define DEIT_LAYER7_LN_AFTER_SCALE_ACT     CAL_SCALE(15.01353f)
#define DEIT_LAYER7_INTERMEDIATE_SCALE_ACT CAL_SCALE(8.61136f)
#define DEIT_LAYER7_OUTPUT_SCALE_ACT       CAL_SCALE(3.26617f)

// ===========================================================================
// Encoder Layer 8  -- WARNING: LN_after output range is large (~21.5)
//   MLP fc1 scale_in = DEIT_LAYER8_LN_AFTER_SCALE_ACT = 21.54/127 ≈ 0.1696
//   Monitor fc1 accuracy; fp16 fallback may be needed.
// ===========================================================================
#define DEIT_LAYER8_QUERY_SCALE_W          CAL_SCALE(0.31441f)
#define DEIT_LAYER8_KEY_SCALE_W            CAL_SCALE(0.32995f)
#define DEIT_LAYER8_VALUE_SCALE_W          CAL_SCALE(0.23425f)
#define DEIT_LAYER8_ATTN_OUT_SCALE_W       CAL_SCALE(0.22815f)
#define DEIT_LAYER8_FC1_SCALE_W            CAL_SCALE(0.27261f)
#define DEIT_LAYER8_FC2_SCALE_W            CAL_SCALE(0.65652f)
#define DEIT_LAYER8_LN_BEFORE_GAMMA_SCALE_W  CAL_SCALE(1.43623f)
#define DEIT_LAYER8_LN_AFTER_GAMMA_SCALE_W   CAL_SCALE(2.78504f)
#define DEIT_LAYER8_LN_BEFORE_SCALE_ACT    CAL_SCALE(7.67129f)
#define DEIT_LAYER8_QUERY_SCALE_ACT        CAL_SCALE(5.58041f)
#define DEIT_LAYER8_KEY_SCALE_ACT          CAL_SCALE(5.26116f)
#define DEIT_LAYER8_VALUE_SCALE_ACT        CAL_SCALE(4.56383f)
#define DEIT_LAYER8_ATTN_OUT_SCALE_ACT     CAL_SCALE(2.04040f)
#define DEIT_LAYER8_LN_AFTER_SCALE_ACT     CAL_SCALE(21.53599f)
#define DEIT_LAYER8_INTERMEDIATE_SCALE_ACT CAL_SCALE(12.78280f)
#define DEIT_LAYER8_OUTPUT_SCALE_ACT       CAL_SCALE(4.21488f)

// ===========================================================================
// Encoder Layer 9  -- WARNING: LN_after output range is large (~19.9)
//   MLP fc1 scale_in = DEIT_LAYER9_LN_AFTER_SCALE_ACT = 19.93/127 ≈ 0.1570
// ===========================================================================
#define DEIT_LAYER9_QUERY_SCALE_W          CAL_SCALE(0.23616f)
#define DEIT_LAYER9_KEY_SCALE_W            CAL_SCALE(0.30561f)
#define DEIT_LAYER9_VALUE_SCALE_W          CAL_SCALE(0.22049f)
#define DEIT_LAYER9_ATTN_OUT_SCALE_W       CAL_SCALE(0.27018f)
#define DEIT_LAYER9_FC1_SCALE_W            CAL_SCALE(0.28005f)
#define DEIT_LAYER9_FC2_SCALE_W            CAL_SCALE(0.60037f)
#define DEIT_LAYER9_LN_BEFORE_GAMMA_SCALE_W  CAL_SCALE(1.45800f)
#define DEIT_LAYER9_LN_AFTER_GAMMA_SCALE_W   CAL_SCALE(2.60401f)
#define DEIT_LAYER9_LN_BEFORE_SCALE_ACT    CAL_SCALE(7.70745f)
#define DEIT_LAYER9_QUERY_SCALE_ACT        CAL_SCALE(4.90431f)
#define DEIT_LAYER9_KEY_SCALE_ACT          CAL_SCALE(5.22387f)
#define DEIT_LAYER9_VALUE_SCALE_ACT        CAL_SCALE(4.47596f)
#define DEIT_LAYER9_ATTN_OUT_SCALE_ACT     CAL_SCALE(1.38728f)
#define DEIT_LAYER9_LN_AFTER_SCALE_ACT     CAL_SCALE(19.93381f)
#define DEIT_LAYER9_INTERMEDIATE_SCALE_ACT CAL_SCALE(11.18069f)
#define DEIT_LAYER9_OUTPUT_SCALE_ACT       CAL_SCALE(4.62030f)

// ===========================================================================
// Encoder Layer 10
// ===========================================================================
#define DEIT_LAYER10_QUERY_SCALE_W         CAL_SCALE(0.18212f)
#define DEIT_LAYER10_KEY_SCALE_W           CAL_SCALE(0.25894f)
#define DEIT_LAYER10_VALUE_SCALE_W         CAL_SCALE(0.23655f)
#define DEIT_LAYER10_ATTN_OUT_SCALE_W      CAL_SCALE(0.28978f)
#define DEIT_LAYER10_FC1_SCALE_W           CAL_SCALE(0.26097f)
#define DEIT_LAYER10_FC2_SCALE_W           CAL_SCALE(0.75314f)
#define DEIT_LAYER10_LN_BEFORE_GAMMA_SCALE_W CAL_SCALE(1.36706f)
#define DEIT_LAYER10_LN_AFTER_GAMMA_SCALE_W  CAL_SCALE(2.16435f)
#define DEIT_LAYER10_LN_BEFORE_SCALE_ACT   CAL_SCALE(6.44657f)
#define DEIT_LAYER10_QUERY_SCALE_ACT       CAL_SCALE(4.23688f)
#define DEIT_LAYER10_KEY_SCALE_ACT         CAL_SCALE(4.64299f)
#define DEIT_LAYER10_VALUE_SCALE_ACT       CAL_SCALE(4.54021f)
#define DEIT_LAYER10_ATTN_OUT_SCALE_ACT    CAL_SCALE(1.23513f)
#define DEIT_LAYER10_LN_AFTER_SCALE_ACT    CAL_SCALE(15.32907f)
#define DEIT_LAYER10_INTERMEDIATE_SCALE_ACT CAL_SCALE(10.01933f)
#define DEIT_LAYER10_OUTPUT_SCALE_ACT      CAL_SCALE(5.29094f)

// ===========================================================================
// Encoder Layer 11
// ===========================================================================
#define DEIT_LAYER11_QUERY_SCALE_W         CAL_SCALE(0.18781f)
#define DEIT_LAYER11_KEY_SCALE_W           CAL_SCALE(0.27419f)
#define DEIT_LAYER11_VALUE_SCALE_W         CAL_SCALE(0.26190f)
#define DEIT_LAYER11_ATTN_OUT_SCALE_W      CAL_SCALE(0.51263f)
#define DEIT_LAYER11_FC1_SCALE_W           CAL_SCALE(0.40897f)
#define DEIT_LAYER11_FC2_SCALE_W           CAL_SCALE(0.82219f)
#define DEIT_LAYER11_LN_BEFORE_GAMMA_SCALE_W CAL_SCALE(1.26872f)
#define DEIT_LAYER11_LN_AFTER_GAMMA_SCALE_W  CAL_SCALE(1.64174f)
#define DEIT_LAYER11_LN_BEFORE_SCALE_ACT   CAL_SCALE(7.55208f)
#define DEIT_LAYER11_QUERY_SCALE_ACT       CAL_SCALE(4.42788f)
#define DEIT_LAYER11_KEY_SCALE_ACT         CAL_SCALE(4.81031f)
#define DEIT_LAYER11_VALUE_SCALE_ACT       CAL_SCALE(4.67493f)
#define DEIT_LAYER11_ATTN_OUT_SCALE_ACT    CAL_SCALE(4.75042f)
#define DEIT_LAYER11_LN_AFTER_SCALE_ACT    CAL_SCALE(8.25825f)
#define DEIT_LAYER11_INTERMEDIATE_SCALE_ACT CAL_SCALE(8.89908f)
#define DEIT_LAYER11_OUTPUT_SCALE_ACT      CAL_SCALE(5.24576f)

// ===========================================================================
// Final LayerNorm (vit.layernorm) and Classifier
// ===========================================================================
// Weight: min=0.2758, max=2.2920
#define DEIT_LAYERNORM_FINAL_GAMMA_SCALE_W  CAL_SCALE(2.29199f)
// Activation output: min=-10.268, max=11.028
#define DEIT_LAYERNORM_FINAL_SCALE_ACT      CAL_SCALE(11.02816f)  // -> scale_in for classifier

// Classifier weight: min=-0.1889, max=0.2060
#define DEIT_CLASSIFIER_SCALE_W             CAL_SCALE(0.20601f)
// Classifier output: min=-4.378, max=8.183
#define DEIT_CLASSIFIER_SCALE_ACT           CAL_SCALE(8.18303f)

// ===========================================================================
// Convenience aliases: fully-derivable scale_in values
//
//   Q/K/V projections -- scale_in = LN_before output scale
//   MLP fc1           -- scale_in = LN_after output scale
//   MLP fc2           -- scale_in = intermediate (fc1 out) scale
//   classifier        -- scale_in = final LN output scale
// ===========================================================================
#define DEIT_LAYER0_QKV_SCALE_IN    DEIT_LAYER0_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER0_FC1_SCALE_IN    DEIT_LAYER0_LN_AFTER_SCALE_ACT
#define DEIT_LAYER0_FC2_SCALE_IN    DEIT_LAYER0_INTERMEDIATE_SCALE_ACT

#define DEIT_LAYER1_QKV_SCALE_IN    DEIT_LAYER1_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER1_FC1_SCALE_IN    DEIT_LAYER1_LN_AFTER_SCALE_ACT
#define DEIT_LAYER1_FC2_SCALE_IN    DEIT_LAYER1_INTERMEDIATE_SCALE_ACT

#define DEIT_LAYER2_QKV_SCALE_IN    DEIT_LAYER2_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER2_FC1_SCALE_IN    DEIT_LAYER2_LN_AFTER_SCALE_ACT
#define DEIT_LAYER2_FC2_SCALE_IN    DEIT_LAYER2_INTERMEDIATE_SCALE_ACT

#define DEIT_LAYER3_QKV_SCALE_IN    DEIT_LAYER3_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER3_FC1_SCALE_IN    DEIT_LAYER3_LN_AFTER_SCALE_ACT
#define DEIT_LAYER3_FC2_SCALE_IN    DEIT_LAYER3_INTERMEDIATE_SCALE_ACT

#define DEIT_LAYER4_QKV_SCALE_IN    DEIT_LAYER4_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER4_FC1_SCALE_IN    DEIT_LAYER4_LN_AFTER_SCALE_ACT
#define DEIT_LAYER4_FC2_SCALE_IN    DEIT_LAYER4_INTERMEDIATE_SCALE_ACT

#define DEIT_LAYER5_QKV_SCALE_IN    DEIT_LAYER5_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER5_FC1_SCALE_IN    DEIT_LAYER5_LN_AFTER_SCALE_ACT
#define DEIT_LAYER5_FC2_SCALE_IN    DEIT_LAYER5_INTERMEDIATE_SCALE_ACT

#define DEIT_LAYER6_QKV_SCALE_IN    DEIT_LAYER6_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER6_FC1_SCALE_IN    DEIT_LAYER6_LN_AFTER_SCALE_ACT
#define DEIT_LAYER6_FC2_SCALE_IN    DEIT_LAYER6_INTERMEDIATE_SCALE_ACT

#define DEIT_LAYER7_QKV_SCALE_IN    DEIT_LAYER7_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER7_FC1_SCALE_IN    DEIT_LAYER7_LN_AFTER_SCALE_ACT
#define DEIT_LAYER7_FC2_SCALE_IN    DEIT_LAYER7_INTERMEDIATE_SCALE_ACT

#define DEIT_LAYER8_QKV_SCALE_IN    DEIT_LAYER8_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER8_FC1_SCALE_IN    DEIT_LAYER8_LN_AFTER_SCALE_ACT   // ~0.1696, see warning
#define DEIT_LAYER8_FC2_SCALE_IN    DEIT_LAYER8_INTERMEDIATE_SCALE_ACT

#define DEIT_LAYER9_QKV_SCALE_IN    DEIT_LAYER9_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER9_FC1_SCALE_IN    DEIT_LAYER9_LN_AFTER_SCALE_ACT   // ~0.1570, see warning
#define DEIT_LAYER9_FC2_SCALE_IN    DEIT_LAYER9_INTERMEDIATE_SCALE_ACT

#define DEIT_LAYER10_QKV_SCALE_IN   DEIT_LAYER10_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER10_FC1_SCALE_IN   DEIT_LAYER10_LN_AFTER_SCALE_ACT
#define DEIT_LAYER10_FC2_SCALE_IN   DEIT_LAYER10_INTERMEDIATE_SCALE_ACT

#define DEIT_LAYER11_QKV_SCALE_IN   DEIT_LAYER11_LN_BEFORE_SCALE_ACT
#define DEIT_LAYER11_FC1_SCALE_IN   DEIT_LAYER11_LN_AFTER_SCALE_ACT
#define DEIT_LAYER11_FC2_SCALE_IN   DEIT_LAYER11_INTERMEDIATE_SCALE_ACT

#define DEIT_CLASSIFIER_SCALE_IN    DEIT_LAYERNORM_FINAL_SCALE_ACT

#endif // QUANTIZATION_PARAMS_DEIT_H
