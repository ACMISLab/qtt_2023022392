/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0088
 * Dataset record id: seed_101_codenet_snippet_5b59199cab44fb14
 * sample_id: seed_101_codenet_snippet_5b59199cab44fb14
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
double seed_fn_101_codenet_snip(const _Float16 *restrict in, float *restrict dp, int n, int maxones, int maxtwos, int maxthrees) {
    int dj = maxtwos + 2;
    int dk = maxthrees + 2;
    int span = n > 0 ? n : 1;
    for (int k = 0; k <= maxthrees; ++k) {
        for (int j = 0; j <= maxtwos - k; ++j) {
            for (int i = 0; i <= maxones - j - k; ++i) {
                int sum = i + j + k;
                if (sum == 0) {
                    continue;
                }
                int idx = ((i * dj) + j) * dk + k;
                float x = (float)in[(i + j + k) % span];
                float v = (float)n / (float)sum + 0.25f * x / (float)sum;
                if (i > 0) {
                    int idx0 = (((i - 1) * dj) + j) * dk + k;
                    v += dp[idx0] * (float)i / (float)sum;
                }
                if (j > 0) {
                    int idx1 = (((i + 1) * dj) + (j - 1)) * dk + k;
                    v += dp[idx1] * (float)j / (float)sum;
                }
                if (k > 0) {
                    int idx2 = ((i * dj) + (j + 1)) * dk + (k - 1);
                    v += dp[idx2] * (float)k / (float)sum;
                }
                dp[idx] = v;
            }
        }
    }
    return (double)dp[(maxones * dj) * dk];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_101_codenet_snip(const _Float16 *restrict in, float *restrict dp, int n, int maxones, int maxtwos,
                               int maxthrees) {
    const int dj = maxtwos + 2;
    const int dk = maxthrees + 2;
    const uint32_t span = (uint32_t)((n > 0) ? n : 1);
    const ptrdiff_t dp_stride_elems = (ptrdiff_t)dj * (ptrdiff_t)dk;
    const ptrdiff_t dp_stride_bytes = dp_stride_elems * (ptrdiff_t)sizeof(float);

    for (int k = 0; k <= maxthrees; ++k) {
        for (int j = 0; j <= maxtwos - k; ++j) {
            const int imax = maxones - j - k;
            if (imax < 0) {
                continue;
            }

            int i = ((j == 0) && (k == 0)) ? 1 : 0;
            float prev = (i > 0) ? dp[0] : 0.0f;

            for (; i <= imax;) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(imax - i + 1));

                const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                const vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
                const vuint32m1_t vsum = __riscv_vadd_vx_u32m1(vi, (uint32_t)(j + k), vl);

                const vfloat32m1_t sum_f = __riscv_vfcvt_f_xu_v_f32m1(vsum, vl);
                const vfloat32m1_t one = __riscv_vfmv_v_f_f32m1(1.0f, vl);
                const vfloat32m1_t inv = __riscv_vfdiv_vv_f32m1(one, sum_f, vl);

                const vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vsum, span, vl);
                const vuint32m1_t vbytes = __riscv_vsll_vx_u32m1(vmod, 1, vl);
                const vfloat16mf2_t xin_h = __riscv_vluxei32_v_f16mf2(in, vbytes, vl);
                const vfloat32m1_t xin = __riscv_vfwcvt_f_f_v_f32m1(xin_h, vl);

                vfloat32m1_t a = __riscv_vfmul_vf_f32m1(inv, (float)n, vl);

                const vfloat32m1_t invq = __riscv_vfmul_vf_f32m1(inv, 0.25f, vl);
                a = __riscv_vfadd_vv_f32m1(a, __riscv_vfmul_vv_f32m1(xin, invq, vl), vl);

                if (j > 0) {
                    const int idx1_base = (((i + 1) * dj) + (j - 1)) * dk + k;
                    const float *p1 = dp + idx1_base;
                    const vfloat32m1_t dp1 = __riscv_vlse32_v_f32m1(p1, dp_stride_bytes, vl);
                    const vfloat32m1_t wj = __riscv_vfmul_vf_f32m1(inv, (float)j, vl);
                    a = __riscv_vfadd_vv_f32m1(a, __riscv_vfmul_vv_f32m1(dp1, wj, vl), vl);
                }

                if (k > 0) {
                    const int idx2_base = ((i * dj) + (j + 1)) * dk + (k - 1);
                    const float *p2 = dp + idx2_base;
                    const vfloat32m1_t dp2 = __riscv_vlse32_v_f32m1(p2, dp_stride_bytes, vl);
                    const vfloat32m1_t wk = __riscv_vfmul_vf_f32m1(inv, (float)k, vl);
                    a = __riscv_vfadd_vv_f32m1(a, __riscv_vfmul_vv_f32m1(dp2, wk, vl), vl);
                }

                vfloat32m1_t b = __riscv_vfmul_vv_f32m1(__riscv_vfcvt_f_xu_v_f32m1(vi, vl), inv, vl);

                vfloat32m1_t A = a;
                vfloat32m1_t B = b;
                const vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                const vfloat32m1_t o = __riscv_vfmv_v_f_f32m1(1.0f, vl);

                for (size_t off = 1; off < vl; off <<= 1) {
                    const vfloat32m1_t A_shift = __riscv_vslideup_vx_f32m1(z, A, off, vl);
                    const vfloat32m1_t B_shift = __riscv_vslideup_vx_f32m1(o, B, off, vl);
                    A = __riscv_vfadd_vv_f32m1(A, __riscv_vfmul_vv_f32m1(B, A_shift, vl), vl);
                    B = __riscv_vfmul_vv_f32m1(B, B_shift, vl);
                }

                const vfloat32m1_t prev_v = __riscv_vfmv_v_f_f32m1(prev, vl);
                const vfloat32m1_t out = __riscv_vfadd_vv_f32m1(A, __riscv_vfmul_vv_f32m1(B, prev_v, vl), vl);

                const int idx_base = ((i * dj) + j) * dk + k;
                float *pout = dp + idx_base;
                __riscv_vsse32_v_f32m1(pout, dp_stride_bytes, out, vl);

                prev = pout[(vl - 1) * dp_stride_elems];
                i += (int)vl;
            }
        }
    }
    return (double)dp[(maxones * dj) * dk];
}
