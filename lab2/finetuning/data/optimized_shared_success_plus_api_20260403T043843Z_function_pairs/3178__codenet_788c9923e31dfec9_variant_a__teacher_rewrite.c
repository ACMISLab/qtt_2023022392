/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3178
 * Dataset record id: teacher::codenet_788c9923e31dfec9_variant_a::grounded_direct_v1
 * sample_id: codenet_788c9923e31dfec9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int update_stride_masked_sum(const int *values, int *mask, int n, int tolerance)
{
    int toggles = 0;
    int total = 0;

    if (n <= 0) {
        return 0;
    }

    for (int i = 1; i < n; ++i) {
        if (mask[i] == 0) {
            continue;
        }

        int base = values[i];
        int step = i + 1;

        for (int j = i + step; j < n; j += step) {
            int diff = values[j] - base;
            if (diff > tolerance) {
                if (mask[j] != 0) {
                    mask[j] = 0;
                    ++toggles;
                }
            } else if (diff < -tolerance) {
                if (mask[j] == 0) {
                    mask[j] = 1;
                    ++toggles;
                }
            }
        }
    }

    for (int k = 0; k < n; ++k) {
        if (mask[k] != 0) {
            total += *(values + k);
        }
    }

    return total - toggles;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_stride_masked_sum(const int *values, int *mask, int n, int tolerance)
{
    int toggles = 0;
    int total = 0;

    if (n <= 0) {
        return 0;
    }

    for (int i = 1; i < n; ++i) {
        if (mask[i] == 0) {
            continue;
        }

        int base = values[i];
        int step = i + 1;

        for (int j = i + step; j < n; j += step) {
            int diff = values[j] - base;
            if (diff > tolerance) {
                if (mask[j] != 0) {
                    mask[j] = 0;
                    ++toggles;
                }
            } else if (diff < -tolerance) {
                if (mask[j] == 0) {
                    mask[j] = 1;
                    ++toggles;
                }
            }
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    if (vlmax == 0) {
        for (int k = 0; k < n; ++k) {
            if (mask[k] != 0) {
                total += values[k];
            }
        }
        return total - toggles;
    }

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int k = 0; k < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
        vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(values + k), vl);
        vint32m1_t vmask = __riscv_vle32_v_i32m1((const int32_t *)(mask + k), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vmask, 0, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vvals, vl);
        k += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    total = __riscv_vmv_x_s_i32m1_i32(vred);

    return total - toggles;
}
