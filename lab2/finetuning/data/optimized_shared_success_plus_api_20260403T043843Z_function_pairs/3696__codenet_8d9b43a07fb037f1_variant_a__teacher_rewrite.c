/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3696
 * Dataset record id: teacher::codenet_8d9b43a07fb037f1_variant_a::grounded_direct_v1
 * sample_id: codenet_8d9b43a07fb037f1_variant_a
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
int strided_prefix_anomaly(const int *x, int n, int stride, int low, int high, int *prefix)
{
    if (!x || !prefix || n <= 0 || stride <= 0 || low > high) {
        return 0;
    }

    int running = 0;
    int anomaly_count = 0;

    for (int i = 0; i < n; ++i) {
        int v = x[i * stride];
        if (v < low) {
            running -= (low - v);
            anomaly_count++;
        } else if (v > high) {
            running += (v - high);
            anomaly_count++;
        } else {
            running += (v - low) & 1;
        }
        prefix[i] = running;
    }

    int penalty_sum = 0;
    for (int i = 1; i < n; ++i) {
        int step = prefix[i] - prefix[i - 1];
        if (step < 0) {
            penalty_sum -= step;
        } else if ((i % 3) == 0) {
            penalty_sum += step;
        }
    }

    return anomaly_count + penalty_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_prefix_anomaly(const int *x, int n, int stride, int low, int high, int *prefix)
{
    if (!x || !prefix || n <= 0 || stride <= 0 || low > high) {
        return 0;
    }

    int running = 0;
    int anomaly_count = 0;

    for (int i = 0; i < n; ++i) {
        int v = x[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (v < low) {
            running -= (low - v);
            anomaly_count++;
        } else if (v > high) {
            running += (v - high);
            anomaly_count++;
        } else {
            running += (v - low) & 1;
        }
        prefix[i] = running;
    }

    int penalty_sum = 0;
    if (n > 1) {
        size_t len = (size_t)(n - 1);
        size_t vlmax = __riscv_vsetvl_e32m1(len);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 1; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vcur = __riscv_vle32_v_i32m1(prefix + i, vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1(prefix + i - 1, vl);
            vint32m1_t vstep = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vstep, vl);
            vint32m1_t vneg_contrib = __riscv_vmax_vx_i32m1(vneg, 0, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vneg_contrib, vl);
            i += (int)vl;
        }

        int m = (n - 1) / 3;
        if (m > 0) {
            ptrdiff_t byte_stride = (ptrdiff_t)(3 * (int)sizeof(int));
            int t = 0;
            while (t < m) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(m - t));
                const int *base_cur = prefix + (ptrdiff_t)(3 * (t + 1));
                const int *base_prev = base_cur - 1;
                vint32m1_t vcur = __riscv_vlse32_v_i32m1(base_cur, byte_stride, vl);
                vint32m1_t vprev = __riscv_vlse32_v_i32m1(base_prev, byte_stride, vl);
                vint32m1_t vstep = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
                vint32m1_t vpos_contrib = __riscv_vmax_vx_i32m1(vstep, 0, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vpos_contrib, vl);
                t += (int)vl;
            }
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        penalty_sum = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return anomaly_count + penalty_sum;
}
