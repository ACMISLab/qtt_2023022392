/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2049
 * Dataset record id: teacher::codenet_49a6697e2fcbffdd_variant_a::grounded_direct_v1
 * sample_id: codenet_49a6697e2fcbffdd_variant_a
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
int reduce_after_stride_prune(const int *values, int n, const int *steps, int step_count, unsigned char *keep)
{
    if (values == 0 || keep == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    if (steps != 0 && step_count > 0) {
        for (int k = 0; k < step_count; ++k) {
            int s = steps[k];
            if (s <= 1 || s >= n) {
                continue;
            }

            for (int pos = s * 2; pos < n; pos += s) {
                int prev = values[pos - s];
                int cur = values[pos];
                if (cur <= prev) {
                    keep[pos] = 0;
                }
            }
        }
    }

    int sum = 0;
    for (int i = 0; i < n; ++i) {
        if (keep[i]) {
            sum += values[i];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_after_stride_prune(const int *values, int n, const int *steps, int step_count, unsigned char *keep)
{
    if (values == 0 || keep == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    if (steps != 0 && step_count > 0) {
        for (int k = 0; k < step_count; ++k) {
            int s = steps[k];
            if (s <= 1 || s >= n) {
                continue;
            }

            for (int pos = s * 2; pos < n; pos += s) {
                int prev = values[pos - s];
                int cur = values[pos];
                if (cur <= prev) {
                    keep[pos] = 0;
                }
            }
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
        vuint8mf4_t vkeep = __riscv_vle8_v_u8mf4(keep + i, vl);
        vbool32_t m_keep = __riscv_vmsne_vx_u8mf4_b32(vkeep, 0, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m_keep, vacc, vvals, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
