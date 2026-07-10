/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0508
 * Dataset record id: teacher::codenet_0f67006af6c21064_variant_a::grounded_direct_v1
 * sample_id: codenet_0f67006af6c21064_variant_a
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
int fuse_stride_candidates(const int *src, int n, int threshold, int *state, long long *reduction) {
    if (!src || !state || !reduction || n <= 0) {
        return 0;
    }

    long long sum = 0;
    int chosen = 0;

    for (int i = 0; i < n; ++i) {
        state[i] = 0;
    }

    for (int i = 3; i < n; i += 2) {
        int pivot = src[i];
        if (pivot < threshold || state[i] < 0) {
            continue;
        }

        state[i] = 2;
        sum += pivot;
        chosen++;

        for (int j = i + i; j < n; j += i) {
            int value = src[j];
            if (value <= pivot) {
                state[j] = -1;
            } else if (state[j] == 0) {
                state[j] = 1;
                sum += (long long)(value - pivot);
            }
        }
    }

    for (int i = 0; i < n; i += 4) {
        if (state[i] == 0) {
            sum += src[i];
        }
    }

    *reduction = sum;
    return chosen;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_stride_candidates(const int *src, int n, int threshold, int *state, long long *reduction)
{
    if (!src || !state || !reduction || n <= 0) {
        return 0;
    }

    long long sum = 0;
    int chosen = 0;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(state + i, vzero, vl);
        i += (int)vl;
    }

    for (int i = 3; i < n; i += 2) {
        int pivot = src[i];
        if (pivot < threshold || state[i] < 0) {
            continue;
        }

        state[i] = 2;
        sum += pivot;
        chosen++;

        for (int j = i + i; j < n; j += i) {
            int value = src[j];
            if (value <= pivot) {
                state[j] = -1;
            } else if (state[j] == 0) {
                state[j] = 1;
                sum += (long long)(value - pivot);
            }
        }
    }

    for (int i = 0; i < n; i += 4) {
        if (state[i] == 0) {
            sum += src[i];
        }
    }

    *reduction = sum;
    return chosen;
}
