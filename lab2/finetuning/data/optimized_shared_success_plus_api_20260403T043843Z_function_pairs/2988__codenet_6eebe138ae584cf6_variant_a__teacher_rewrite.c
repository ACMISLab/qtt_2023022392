/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2988
 * Dataset record id: teacher::codenet_6eebe138ae584cf6_variant_a::grounded_direct_v1
 * sample_id: codenet_6eebe138ae584cf6_variant_a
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
int select_strided_candidates(const int *values, int n, int min_value, int step, int *picked_values, unsigned char *suppressed, long long *picked_sum) {
    int count = 0;
    long long sum = 0;
    int stride = step > 0 ? step : 1;

    for (int i = 0; i < n; ++i) {
        suppressed[i] = 0;
    }

    for (int i = 0; i < n; ++i) {
        if (suppressed[i] != 0 || values[i] < min_value) {
            continue;
        }

        picked_values[count++] = values[i];
        sum += values[i];

        for (int j = i + stride; j < n; j += stride) {
            if (values[j] <= values[i]) {
                suppressed[j] = 1;
            }
        }
    }

    if (picked_sum != 0) {
        *picked_sum = sum;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_strided_candidates(const int *values, int n, int min_value, int step, int *picked_values, unsigned char *suppressed, long long *picked_sum)
{
    int count = 0;
    long long sum = 0;
    int stride = step > 0 ? step : 1;
    ptrdiff_t sup_stride = (ptrdiff_t)stride;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(suppressed + i, vz, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (i = 0; i < n; ++i) {
        if (suppressed[i] != 0 || values[i] < min_value) {
            continue;
        }

        picked_values[count++] = values[i];
        sum += (long long)values[i];

        int j = i + stride;
        if (j >= n) {
            continue;
        }

        int pivot = values[i];
        int remaining = 1 + (n - 1 - j) / stride;
        int base_idx = j;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vvals = __riscv_vlse32_v_i32m1(values + base_idx, byte_stride, vl);
            vbool32_t m = __riscv_vmsle_vx_i32m1_b32(vvals, pivot, vl);
            vuint8mf4_t vone = __riscv_vmv_v_x_u8mf4(1, vl);
            __riscv_vsse8_v_u8mf4_m(m, suppressed + base_idx, sup_stride, vone, vl);

            base_idx += (int)vl * stride;
            remaining -= (int)vl;
        }
    }

    if (picked_sum != 0) {
        *picked_sum = sum;
    }

    return count;
}
