/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1830
 * Dataset record id: teacher::codenet_41de33888c01a04e_variant_a::grounded_direct_v1
 * sample_id: codenet_41de33888c01a04e_variant_a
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
int reorder_stride_and_reduce(int *values, int length, int stride, int upper_bound, long long *sum_out)
{
    int pass;
    int swap_count = 0;
    int clip_count = 0;
    long long sum = 0;

    if (values == 0 || sum_out == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (pass = 0; pass < length - 1; ++pass) {
        int moved = 0;
        int j;

        for (j = 0; j < length - 1 - pass; ++j) {
            int idx = j * stride;
            int next = idx + stride;

            if (values[next] > values[idx]) {
                int tmp = values[idx];
                values[idx] = values[next];
                values[next] = tmp;
                moved = 1;
                swap_count++;
            }

            if (values[idx] > upper_bound) {
                values[idx] = upper_bound;
                clip_count++;
            }
            if (values[next] > upper_bound) {
                values[next] = upper_bound;
                clip_count++;
            }
        }

        if (!moved) {
            break;
        }
    }

    for (pass = 0; pass < length; ++pass) {
        sum += values[pass * stride];
    }

    *sum_out = sum;
    return swap_count + clip_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reorder_stride_and_reduce(int *values, int length, int stride, int upper_bound, long long *sum_out)
{
    int pass;
    int swap_count = 0;
    int clip_count = 0;
    long long sum = 0;

    if (values == 0 || sum_out == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (pass = 0; pass < length - 1; ++pass) {
        int moved = 0;
        int j;

        for (j = 0; j < length - 1 - pass; ++j) {
            int idx = j * stride;
            int next = idx + stride;

            if (values[next] > values[idx]) {
                int tmp = values[idx];
                values[idx] = values[next];
                values[next] = tmp;
                moved = 1;
                swap_count++;
            }

            if (values[idx] > upper_bound) {
                values[idx] = upper_bound;
                clip_count++;
            }
            if (values[next] > upper_bound) {
                values[next] = upper_bound;
                clip_count++;
            }
        }

        if (!moved) {
            break;
        }
    }

    {
        size_t idx = 0;
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (idx < (size_t)length) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)length - idx);
            vint32m1_t v = __riscv_vlse32_v_i32m1(values + (ptrdiff_t)idx * stride, byte_stride, vl);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
            vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, v64, vl);
            idx += vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        int64_t partial[1];
        __riscv_vse64_v_i64m1(partial, vred, 1);
        sum = (long long)partial[0];
    }

    *sum_out = sum;
    return swap_count + clip_count;
}
