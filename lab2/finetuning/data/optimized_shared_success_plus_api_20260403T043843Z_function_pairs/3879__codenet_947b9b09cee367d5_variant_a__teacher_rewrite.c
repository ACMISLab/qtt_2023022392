/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3879
 * Dataset record id: teacher::codenet_947b9b09cee367d5_variant_a::grounded_direct_v1
 * sample_id: codenet_947b9b09cee367d5_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int compute_strided_transition_score(const int *x, int n, int stages, int window, int stride, int *dp) {
    if (x == 0 || dp == 0 || n <= 0 || stages < 0 || window <= 0) {
        return 0;
    }

    int step = stride > 0 ? stride : 1;

    for (int i = 0; i < n; ++i) {
        dp[i] = x[i] > 0 ? 1 : 0;
    }

    for (int s = 1; s <= stages; ++s) {
        int prev_base = (s - 1) * n;
        int curr_base = s * n;

        for (int i = 0; i < n; ++i) {
            int acc = 0;
            int t_max = window < i ? window : i;

            for (int t = 1; t <= t_max; ++t) {
                int left = i - t;
                int prev_val = dp[prev_base + left];

                if (x[i] >= x[left]) {
                    acc += prev_val;
                } else {
                    acc += prev_val > 0 ? (prev_val - 1) : 0;
                }
            }

            if (i > 0 && acc < dp[curr_base + i - 1]) {
                int smooth = dp[curr_base + i - 1] - 1;
                dp[curr_base + i] = smooth > 0 ? smooth : 0;
            } else {
                dp[curr_base + i] = acc;
            }
        }
    }

    int last_base = stages * n;
    int reduced = 0;

    for (int i = 0; i < n; i += step) {
        int v = dp[last_base + i];
        if (((i / step) & 1) == 0) {
            reduced += v;
        } else if (v < reduced) {
            reduced -= v;
        } else {
            reduced += v / 2;
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_strided_transition_score(const int *x, int n, int stages, int window, int stride, int *dp)
{
    if (x == 0 || dp == 0 || n <= 0 || stages < 0 || window <= 0) {
        return 0;
    }

    int step = stride > 0 ? stride : 1;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1(x + i, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vx, 0, vl);

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vout = __riscv_vadd_vv_i32m1_m(m_pos, vout, vone, vl);

        __riscv_vse32_v_i32m1(dp + i, vout, vl);
        i += (int)vl;
    }

    for (int s = 1; s <= stages; ++s) {
        int prev_base = (s - 1) * n;
        int curr_base = s * n;

        for (int i = 0; i < n; ++i) {
            int acc = 0;
            int t_max = window < i ? window : i;
            int x_i = x[i];

            if (t_max > 0) {
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                const int *x_left = x + (i - t_max);
                const int *dp_prev = dp + prev_base + (i - t_max);
                int remaining = t_max;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    vint32m1_t vx_left = __riscv_vle32_v_i32m1(x_left, vl);
                    vint32m1_t vprev = __riscv_vle32_v_i32m1(dp_prev, vl);

                    vbool32_t m_ge = __riscv_vmsle_vx_i32m1_b32(vx_left, x_i, vl);
                    vacc = __riscv_vadd_vv_i32m1_m(m_ge, vacc, vprev, vl);

                    vbool32_t m_prev_pos = __riscv_vmsgt_vx_i32m1_b32(vprev, 0, vl);
                    vint32m1_t vprev_m1 = __riscv_vsub_vx_i32m1(vprev, 1, vl);

                    vint32m1_t valt = __riscv_vmv_v_x_i32m1(0, vl);
                    valt = __riscv_vadd_vv_i32m1_m(m_prev_pos, valt, vprev_m1, vl);

                    vbool32_t m_not_ge = __riscv_vmnot_m_b32(m_ge, vl);
                    vacc = __riscv_vadd_vv_i32m1_m(m_not_ge, vacc, valt, vl);

                    x_left += vl;
                    dp_prev += vl;
                    remaining -= (int)vl;
                }

                (void)__riscv_vsetvl_e32m1(vlmax);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
                acc = (int)__riscv_vmv_x_s_i32m1_i32(vred);
            }

            if (i > 0 && acc < dp[curr_base + i - 1]) {
                int smooth = dp[curr_base + i - 1] - 1;
                dp[curr_base + i] = smooth > 0 ? smooth : 0;
            } else {
                dp[curr_base + i] = acc;
            }
        }
    }

    int last_base = stages * n;
    int reduced = 0;
    int idx = 0;

    for (int i = 0; i < n; i += step, ++idx) {
        int v = dp[last_base + i];
        if ((idx & 1) == 0) {
            reduced += v;
        } else if (v < reduced) {
            reduced -= v;
        } else {
            reduced += v / 2;
        }
    }

    return reduced;
}
