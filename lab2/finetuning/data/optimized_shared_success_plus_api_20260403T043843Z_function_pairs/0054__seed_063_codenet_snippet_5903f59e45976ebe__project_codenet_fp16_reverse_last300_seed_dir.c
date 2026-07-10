/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0054
 * Dataset record id: seed_063_codenet_snippet_5903f59e45976ebe
 * sample_id: seed_063_codenet_snippet_5903f59e45976ebe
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
float seed_fn_063_codenet_snip(float *restrict dp, const _Float16 *restrict t, const _Float16 *restrict v, int n, int vmax_cap) {
    int total_t = 0;
    for (int i = 0; i < n; ++i) {
        float tf = (float)t[i];
        int ti = (int)tf;
        if (ti > 0) {
            total_t += ti;
        }
    }
    int stride = vmax_cap + 1;
    for (int row = 0; row <= total_t; ++row) {
        for (int k = 0; k <= vmax_cap; ++k) {
            dp[row * stride + k] = -1.0e30f;
        }
    }
    dp[0] = 0.0f;

    int t_cur = 0;
    for (int i = 0; i < n; ++i) {
        int ti = (int)((float)t[i]);
        int vi = (int)((float)v[i]);
        if (ti < 0) {
            ti = 0;
        }
        if (vi < 0) {
            vi = 0;
        }
        if (vi > vmax_cap) {
            vi = vmax_cap;
        }
        for (int j = 0; j < ti; ++j, ++t_cur) {
            int row = t_cur * stride;
            int nxt = (t_cur + 1) * stride;
            for (int k = 0; k <= vi; ++k) {
                float base = dp[row + k];
                float cand0 = base + (float)k;
                if (cand0 > dp[nxt + k]) {
                    dp[nxt + k] = cand0;
                }
                if (k < vi) {
                    float cand1 = base + (float)k + 0.5f;
                    if (cand1 > dp[nxt + (k + 1)]) {
                        dp[nxt + (k + 1)] = cand1;
                    }
                    float cand2 = base + (float)k + 0.25f;
                    if (cand2 > dp[nxt + k]) {
                        dp[nxt + k] = cand2;
                    }
                }
                if (k > 0) {
                    float cand3 = base + (float)k - 0.5f;
                    if (cand3 > dp[nxt + (k - 1)]) {
                        dp[nxt + (k - 1)] = cand3;
                    }
                }
            }
        }
    }
    return dp[t_cur * stride];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_063_codenet_snip(float *restrict dp, const _Float16 *restrict t, const _Float16 *restrict v,
                              int n, int vmax_cap) {
    int total_t = 0;
    for (int i = 0; i < n; ++i) {
        float tf = (float)t[i];
        int ti = (int)tf;
        if (ti > 0) {
            total_t += ti;
        }
    }

    int stride = vmax_cap + 1;
    if (stride > 0) {
        size_t total = (size_t)(total_t + 1) * (size_t)stride;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m8(total - idx);
            vfloat32m8_t vfill = __riscv_vfmv_v_f_f32m8(-1.0e30f, vl);
            __riscv_vse32_v_f32m8(dp + idx, vfill, vl);
            idx += vl;
        }
    } else {
        for (int row = 0; row <= total_t; ++row) {
            for (int k = 0; k <= vmax_cap; ++k) {
                dp[row * stride + k] = -1.0e30f;
            }
        }
    }
    dp[0] = 0.0f;

    int t_cur = 0;
    for (int i = 0; i < n; ++i) {
        int ti = (int)((float)t[i]);
        int vi = (int)((float)v[i]);
        if (ti < 0) {
            ti = 0;
        }
        if (vi < 0) {
            vi = 0;
        }
        if (vi > vmax_cap) {
            vi = vmax_cap;
        }

        for (int j = 0; j < ti; ++j, ++t_cur) {
            float *cur_ptr = dp + (t_cur * stride);
            float *nxt_ptr = dp + ((t_cur + 1) * stride);

            if (vi >= 0) {
                float base0 = cur_ptr[0];
                float best0 = base0;
                if (vi > 0) {
                    float cand2 = base0 + 0.25f;
                    if (cand2 > best0) {
                        best0 = cand2;
                    }
                    float cand3_next = cur_ptr[1] + 0.5f;
                    if (cand3_next > best0) {
                        best0 = cand3_next;
                    }
                }
                nxt_ptr[0] = best0;

                int len = vi + 1;
                int k = 1;
                while (k < len) {
                    size_t vl = __riscv_vsetvl_e32m2((size_t)(len - k));

                    vfloat32m2_t base = __riscv_vle32_v_f32m2(cur_ptr + k, vl);
                    vfloat32m2_t prev = __riscv_vle32_v_f32m2(cur_ptr + k - 1, vl);

                    vuint32m2_t vid = __riscv_vid_v_u32m2(vl);
                    vuint32m2_t idx_u = __riscv_vadd_vx_u32m2(vid, (uint32_t)k, vl);
                    vint32m2_t idx_i = __riscv_vreinterpret_v_u32m2_i32m2(idx_u);
                    vfloat32m2_t idx_f = __riscv_vfcvt_f_x_v_f32m2(idx_i, vl);

                    vfloat32m2_t cand0 = __riscv_vfadd_vv_f32m2(base, idx_f, vl);

                    vbool16_t m_lt_vi = __riscv_vmflt_vf_f32m2_b16(idx_f, (float)vi, vl);
                    vfloat32m2_t vfill = __riscv_vfmv_v_f_f32m2(-1.0e30f, vl);

                    vfloat32m2_t cand2 = __riscv_vfadd_vf_f32m2(cand0, 0.25f, vl);
                    cand2 = __riscv_vmerge_vvm_f32m2(vfill, cand2, m_lt_vi, vl);

                    vfloat32m2_t prevcand = __riscv_vfadd_vv_f32m2(prev, idx_f, vl);
                    prevcand = __riscv_vfsub_vf_f32m2(prevcand, 0.5f, vl);

                    vfloat32m2_t next = __riscv_vle32_v_f32m2_m(m_lt_vi, cur_ptr + k + 1, vl);
                    vfloat32m2_t nextcand = __riscv_vfadd_vv_f32m2(next, idx_f, vl);
                    nextcand = __riscv_vfadd_vf_f32m2(nextcand, 0.5f, vl);
                    nextcand = __riscv_vmerge_vvm_f32m2(vfill, nextcand, m_lt_vi, vl);

                    vfloat32m2_t res = __riscv_vfmax_vv_f32m2(cand0, cand2, vl);
                    res = __riscv_vfmax_vv_f32m2(res, prevcand, vl);
                    res = __riscv_vfmax_vv_f32m2(res, nextcand, vl);

                    __riscv_vse32_v_f32m2(nxt_ptr + k, res, vl);
                    k += (int)vl;
                }
            }
        }
    }

    return dp[t_cur * stride];
}
