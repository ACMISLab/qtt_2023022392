/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6343
 * Dataset record id: teacher::codenet_6699a46c7b7ba983_variant_a::skeleton_first_v1
 * sample_id: codenet_6699a46c7b7ba983_variant_a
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
int accumulate_unique_strided(const int *values, int n, int stride,
                              int *unique_values, int *hist,
                              int max_unique, int *positive_sum)
{
    int unique_count = 0;
    int sum = 0;

    if (!values || !unique_values || !hist || n <= 0 || max_unique <= 0) {
        if (positive_sum) {
            *positive_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; i += stride) {
        int value = *(values + i);
        int found = 0;

        for (int j = 0; j < unique_count; ++j) {
            if (unique_values[j] == value) {
                hist[j] += 1;
                found = 1;
                break;
            }
        }

        if (!found && unique_count < max_unique) {
            unique_values[unique_count] = value;
            hist[unique_count] = 1;
            unique_count += 1;
        }

        if (value > 0) {
            sum += value;
        }
    }

    if (positive_sum) {
        *positive_sum = sum;
    }

    return unique_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_unique_strided(const int *values, int n, int stride, int *unique_values, int *hist, int max_unique, int *positive_sum)
{
    int unique_count = 0;

    if (!values || !unique_values || !hist || n <= 0 || max_unique <= 0) {
        if (positive_sum) {
            *positive_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; i += stride) {
        int value = values[i];
        int found = 0;

        for (int j = 0; j < unique_count; ++j) {
            if (unique_values[j] == value) {
                hist[j] += 1;
                found = 1;
                break;
            }
        }

        if (!found && unique_count < max_unique) {
            unique_values[unique_count] = value;
            hist[unique_count] = 1;
            unique_count += 1;
        }
    }

    if (positive_sum) {
        int count = (n - 1) / stride + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int idx = 0; idx < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
            const int32_t *base = (const int32_t *)(values + (ptrdiff_t)idx * (ptrdiff_t)stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, v, mpos, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vl);
            idx += (int)vl;
        }

        vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero1, vlmax);
        int sum = __riscv_vmv_x_s_i32m1_i32(vred);
        *positive_sum = sum;
    }

    return unique_count;
}
