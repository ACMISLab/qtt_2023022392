/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0090
 * Dataset record id: seed_103_codenet_snippet_0c5ae0dde9cb893f
 * sample_id: seed_103_codenet_snippet_0c5ae0dde9cb893f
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
double seed_fn_103_codenet_snip(const _Float16 *restrict in, float *restrict dp, int n, int x, int y, int z) {
    int dim = n + 2;
    int span = n > 0 ? n : 1;
    int denom_n = n > 0 ? n : 1;
    for (int k = 0; k <= z; ++k) {
        int limj = n < (y + z - k) ? n : (y + z - k);
        if (limj < 0) {
            continue;
        }
        for (int j = 0; j <= limj; ++j) {
            int limi = n < (x + y + z - k - j) ? n : (x + y + z - k - j);
            if (limi < 0) {
                continue;
            }
            for (int i = 0; i <= limi; ++i) {
                int idx = ((i * dim) + j) * dim + k;
                if (i == 0 && j == 0 && k == 0) {
                    dp[idx] = 0.0f;
                    continue;
                }
                float a = (float)(n - i - j - k) / (float)denom_n;
                if (a < 0.0f) {
                    continue;
                }
                float b = (float)i / (float)denom_n;
                float c = (float)j / (float)denom_n;
                float d = (float)k / (float)denom_n;
                float inw = (float)in[(i + j + k) % span];
                float v = 1.0f + 0.25f * inw;
                if (b != 0.0f && i > 0) {
                    int idx0 = (((i - 1) * dim) + j) * dim + k;
                    v += b * dp[idx0];
                }
                if (c != 0.0f && j > 0) {
                    int idx1 = (((i + 1) * dim) + (j - 1)) * dim + k;
                    v += c * dp[idx1];
                }
                if (d != 0.0f && k > 0) {
                    int idx2 = ((i * dim) + (j + 1)) * dim + (k - 1);
                    v += d * dp[idx2];
                }
                float den = 1.0f - a;
                if (den != 0.0f) {
                    v = v / den;
                }
                dp[idx] = v;
            }
        }
    }
    if (x < 0 || y < 0 || z < 0 || x > n || y > n || z > n) {
        return 0.0;
    }
    return (double)dp[((x * dim) + y) * dim + z];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_103_codenet_snip(const _Float16 *restrict in, float *restrict dp, int n, int x, int y, int z) {
    const int dim = n + 2;
    const uint32_t span = (uint32_t)((n > 0) ? n : 1);
    const int denom_n = (n > 0) ? n : 1;
    const float inv_denom = 1.0f / (float)denom_n;
    const ptrdiff_t dp_stride_elems = (ptrdiff_t)dim * (ptrdiff_t)dim;
    const ptrdiff_t dp_stride_bytes = dp_stride_elems * (ptrdiff_t)sizeof(float);

    for (int k = 0; k <= z; ++k) {
        const int limj = (n < (y + z - k)) ? n : (y + z - k);
        if (limj < 0) {
            continue;
        }
        for (int j = 0; j <= limj; ++j) {
            const int limi = (n < (x + y + z - k - j)) ? n : (x + y + z - k - j);
            if (limi < 0) {
                continue;
            }

            int imax = limi;
            if (n > 0) {
                const int rem = n - j - k;
                if (rem < imax) {
                    imax = rem;
                }
            }
            if (imax < 0) {
                continue;
            }

            int i = 0;
            float prev = 0.0f;
            if ((j == 0) && (k == 0)) {
                dp[0] = 0.0f;
                i = 1;
                prev = 0.0f;
                if (i > imax) {
                    continue;
                }
            }

            const float ccoef = (j > 0) ? ((float)j * inv_denom) : 0.0f;
            const float dcoef = (k > 0) ? ((float)k * inv_denom) : 0.0f;
            const vfloat32m1_t one = __riscv_vfmv_v_f_f32m1(1.0f, __riscv_vsetvl_e32m1(1));

            for (; i <= imax;) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(imax - i + 1));

                const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                const vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
                const vuint32m1_t vsum = __riscv_vadd_vx_u32m1(vi, (uint32_t)(j + k), vl);

                const vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vsum, span, vl);
                const vuint32m1_t vbytes = __riscv_vsll_vx_u32m1(vmod, 1, vl);
                const vfloat16mf2_t inw_h = __riscv_vluxei32_v_f16mf2(in, vbytes, vl);
                const vfloat32m1_t inw = __riscv_vfwcvt_f_f_v_f32m1(inw_h, vl);

                vfloat32m1_t v0 = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(inw, 0.25f, vl), 1.0f, vl);
                if (j > 0) {
                    const int idx1_base = (((i + 1) * dim) + (j - 1)) * dim + k;
                    const float *p1 = dp + idx1_base;
                    const vfloat32m1_t dp1 = __riscv_vlse32_v_f32m1(p1, dp_stride_bytes, vl);
                    v0 = __riscv_vfadd_vv_f32m1(v0, __riscv_vfmul_vf_f32m1(dp1, ccoef, vl), vl);
                }
                if (k > 0) {
                    const int idx2_base = ((i * dim) + (j + 1)) * dim + (k - 1);
                    const float *p2 = dp + idx2_base;
                    const vfloat32m1_t dp2 = __riscv_vlse32_v_f32m1(p2, dp_stride_bytes, vl);
                    v0 = __riscv_vfadd_vv_f32m1(v0, __riscv_vfmul_vf_f32m1(dp2, dcoef, vl), vl);
                }

                const vfloat32m1_t sum_f = __riscv_vfcvt_f_xu_v_f32m1(vsum, vl);
                const vfloat32m1_t n_f = __riscv_vfmv_v_f_f32m1((float)n, vl);
                const vfloat32m1_t a = __riscv_vfmul_vf_f32m1(__riscv_vfsub_vv_f32m1(n_f, sum_f, vl), inv_denom, vl);
                const vfloat32m1_t den = __riscv_vfsub_vv_f32m1(__riscv_vfmv_v_f_f32m1(1.0f, vl), a, vl);

                vfloat32m1_t A = __riscv_vfdiv_vv_f32m1(v0, den, vl);
                const vfloat32m1_t b = __riscv_vfmul_vf_f32m1(__riscv_vfcvt_f_xu_v_f32m1(vi, vl), inv_denom, vl);
                vfloat32m1_t B = __riscv_vfdiv_vv_f32m1(b, den, vl);

                vfloat32m1_t AA = A;
                vfloat32m1_t BB = B;
                const vfloat32m1_t zf = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                const vfloat32m1_t of = __riscv_vfmv_v_f_f32m1(1.0f, vl);
                for (size_t off = 1; off < vl; off <<= 1) {
                    const vfloat32m1_t A_shift = __riscv_vslideup_vx_f32m1(zf, AA, off, vl);
                    const vfloat32m1_t B_shift = __riscv_vslideup_vx_f32m1(of, BB, off, vl);
                    AA = __riscv_vfadd_vv_f32m1(AA, __riscv_vfmul_vv_f32m1(BB, A_shift, vl), vl);
                    BB = __riscv_vfmul_vv_f32m1(BB, B_shift, vl);
                }

                const vfloat32m1_t prev_v = __riscv_vfmv_v_f_f32m1(prev, vl);
                const vfloat32m1_t out = __riscv_vfadd_vv_f32m1(AA, __riscv_vfmul_vv_f32m1(BB, prev_v, vl), vl);

                const int idx_base = ((i * dim) + j) * dim + k;
                float *pout = dp + idx_base;
                __riscv_vsse32_v_f32m1(pout, dp_stride_bytes, out, vl);

                prev = pout[(vl - 1) * dp_stride_elems];
                i += (int)vl;
            }
        }
    }

    if (x < 0 || y < 0 || z < 0 || x > n || y > n || z > n) {
        return 0.0;
    }
    return (double)dp[((x * dim) + y) * dim + z];
}
