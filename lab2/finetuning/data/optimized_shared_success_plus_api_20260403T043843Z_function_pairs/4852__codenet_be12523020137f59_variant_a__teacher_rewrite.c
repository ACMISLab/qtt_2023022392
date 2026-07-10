/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4852
 * Dataset record id: teacher::codenet_be12523020137f59_variant_a::grounded_direct_v1
 * sample_id: codenet_be12523020137f59_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int strided_digit_reduce(const int *arr, int n, int stride, int threshold, int *out) {
    int i;
    long long running = 0;
    int updates = 0;

    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < n; ++i) {
        out[i] = 0;
    }

    for (i = 0; i < n; i += stride) {
        int v = *(arr + i);
        running += (long long)v;

        if (v > threshold) {
            out[i] = (int)running;
            updates++;
        } else {
            unsigned long long mag;
            int digits = 1;

            if (running < 0) {
                mag = (unsigned long long)(-(running + 1)) + 1ULL;
            } else {
                mag = (unsigned long long)running;
            }

            while (mag >= 10ULL) {
                mag /= 10ULL;
                digits++;
            }

            out[i] = -digits;
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_digit_reduce(const int *arr, int n, int stride, int threshold, int *out)
{
    int updates = 0;
    long long running = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int j = 0; j < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        __riscv_vse32_v_i32m1(out + j, vzero, vl);
        j += (int)vl;
    }

    const int *arr_ptr = arr;
    int *out_ptr = out;
    for (int i = 0; i < n; i += stride) {
        int v = *arr_ptr;
        running += (long long)v;

        if (v > threshold) {
            *out_ptr = (int)running;
            updates++;
        } else {
            unsigned long long mag;
            int digits = 1;

            if (running < 0) {
                mag = (unsigned long long)(-(running + 1)) + 1ULL;
            } else {
                mag = (unsigned long long)running;
            }

            while (mag >= 10ULL) {
                mag /= 10ULL;
                digits++;
            }

            *out_ptr = -digits;
        }

        arr_ptr += stride;
        out_ptr += stride;
    }

    return updates;
}
