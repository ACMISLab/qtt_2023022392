/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0089
 * Dataset record id: seed_102_codenet_snippet_ca314dc5e07561c2
 * sample_id: seed_102_codenet_snippet_ca314dc5e07561c2
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
double seed_fn_102_codenet_snip(
    const _Float16 *restrict in,
    float *restrict dp,
    int n,
    int ones,
    int twos,
    int threes)
{
    int dim = n + 2;
    int span = n > 0 ? n : 1;
    for (int k = 0; k <= threes; ++k) {
        for (int j = 0; j <= twos; ++j) {
            for (int i = 0; i <= ones; ++i) {
                int idx = ((i * dim) + j) * dim + k;
                int sum = i + j + k;
                if (sum == 0) {
                    dp[idx] = 0.0f;
                    continue;
                }

                float mix = (float)in[sum % span];
                float best = (float)n / (float)sum + 0.25f * mix;
                if (i > 0) {
                    float cand = dp[(((i - 1) * dim) + j) * dim + k] + 1.0f + 0.125f * mix;
                    if (cand > best) {
                        best = cand;
                    }
                }
                if (j > 0) {
                    float cand = dp[((i * dim) + (j - 1)) * dim + k] + 0.75f + 0.125f * mix;
                    if (cand > best) {
                        best = cand;
                    }
                }
                if (k > 0) {
                    float cand = dp[((i * dim) + j) * dim + (k - 1)] + 0.5f + 0.125f * mix;
                    if (cand > best) {
                        best = cand;
                    }
                }
                dp[idx] = best;
            }
        }
    }
    return (double)dp[((ones * dim) + twos) * dim + threes];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_102_codenet_snip(const _Float16 *restrict in, float *restrict dp, int n, int ones, int twos,
                               int threes) {
    const int dim = n + 2;
    const uint32_t span = (uint32_t)((n > 0) ? n : 1);
    const ptrdiff_t dp_stride_elems = (ptrdiff_t)dim * (ptrdiff_t)dim;
    const ptrdiff_t dp_stride_bytes = dp_stride_elems * (ptrdiff_t)sizeof(float);

    for (int k = 0; k <= threes; ++k) {
        for (int j = 0; j <= twos; ++j) {
            const int idx0 = j * dim + k;
            if ((j == 0) && (k == 0)) {
                dp[idx0] = 0.0f;
            } else {
                const int sum0 = j + k;
                const float mix0 = (float)in[sum0 % (int)span];
                float best0 = (float)n / (float)sum0 + 0.25f * mix0;
                const float add0 = 0.125f * mix0;
                if (j > 0) {
                    const float cand = dp[(j - 1) * dim + k] + 0.75f + add0;
                    if (cand > best0) {
                        best0 = cand;
                    }
                }
                if (k > 0) {
                    const float cand = dp[j * dim + (k - 1)] + 0.5f + add0;
                    if (cand > best0) {
                        best0 = cand;
                    }
                }
                dp[idx0] = best0;
            }

            float prev = dp[idx0];
            for (int i = 1; i <= ones;) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(ones - i + 1));

                const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                const vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
                const vuint32m1_t vsum = __riscv_vadd_vx_u32m1(vi, (uint32_t)(j + k), vl);

                const vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vsum, span, vl);
                const vuint32m1_t vbytes = __riscv_vsll_vx_u32m1(vmod, 1, vl);
                const vfloat16mf2_t mix_h = __riscv_vluxei32_v_f16mf2(in, vbytes, vl);
                const vfloat32m1_t mix = __riscv_vfwcvt_f_f_v_f32m1(mix_h, vl);

                const vfloat32m1_t one = __riscv_vfmv_v_f_f32m1(1.0f, vl);
                const vfloat32m1_t sum_f = __riscv_vfcvt_f_xu_v_f32m1(vsum, vl);
                const vfloat32m1_t inv = __riscv_vfdiv_vv_f32m1(one, sum_f, vl);

                const vfloat32m1_t n_div_sum = __riscv_vfmul_vf_f32m1(inv, (float)n, vl);
                const vfloat32m1_t base = __riscv_vfadd_vv_f32m1(n_div_sum, __riscv_vfmul_vf_f32m1(mix, 0.25f, vl), vl);
                const vfloat32m1_t add = __riscv_vfmul_vf_f32m1(mix, 0.125f, vl);

                vfloat32m1_t b = base;
                if (j > 0) {
                    const int idxj_base = (i * dim + (j - 1)) * dim + k;
                    const float *pj = dp + idxj_base;
                    const vfloat32m1_t dpj = __riscv_vlse32_v_f32m1(pj, dp_stride_bytes, vl);
                    b = __riscv_vfmax_vv_f32m1(b, __riscv_vfadd_vv_f32m1(dpj, __riscv_vfadd_vf_f32m1(add, 0.75f, vl), vl), vl);
                }
                if (k > 0) {
                    const int idxk_base = (i * dim + j) * dim + (k - 1);
                    const float *pk = dp + idxk_base;
                    const vfloat32m1_t dpk = __riscv_vlse32_v_f32m1(pk, dp_stride_bytes, vl);
                    b = __riscv_vfmax_vv_f32m1(b, __riscv_vfadd_vv_f32m1(dpk, __riscv_vfadd_vf_f32m1(add, 0.5f, vl), vl), vl);
                }

                vfloat32m1_t C = __riscv_vfadd_vf_f32m1(add, 1.0f, vl);
                vfloat32m1_t B = b;

                const vfloat32m1_t cz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                const vfloat32m1_t bfill = __riscv_vfmv_v_f_f32m1(-__builtin_inff(), vl);
                for (size_t off = 1; off < vl; off <<= 1) {
                    const vfloat32m1_t C_shift = __riscv_vslideup_vx_f32m1(cz, C, off, vl);
                    const vfloat32m1_t B_shift = __riscv_vslideup_vx_f32m1(bfill, B, off, vl);
                    const vfloat32m1_t Cold = C;
                    B = __riscv_vfmax_vv_f32m1(B, __riscv_vfadd_vv_f32m1(B_shift, Cold, vl), vl);
                    C = __riscv_vfadd_vv_f32m1(Cold, C_shift, vl);
                }

                const vfloat32m1_t prev_v = __riscv_vfmv_v_f_f32m1(prev, vl);
                const vfloat32m1_t out = __riscv_vfmax_vv_f32m1(B, __riscv_vfadd_vv_f32m1(C, prev_v, vl), vl);

                const int idx_base = (i * dim + j) * dim + k;
                float *pout = dp + idx_base;
                __riscv_vsse32_v_f32m1(pout, dp_stride_bytes, out, vl);

                prev = pout[(vl - 1) * dp_stride_elems];
                i += (int)vl;
            }
        }
    }
    return (double)dp[((ones * dim) + twos) * dim + threes];
}
