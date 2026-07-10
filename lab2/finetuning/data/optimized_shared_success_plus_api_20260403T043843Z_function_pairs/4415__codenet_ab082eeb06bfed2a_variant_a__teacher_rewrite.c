/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4415
 * Dataset record id: teacher::codenet_ab082eeb06bfed2a_variant_a::grounded_direct_v1
 * sample_id: codenet_ab082eeb06bfed2a_variant_a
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
int build_stride_profile(const int *A, int n, int stride, int *B, int *C) {
    if (!A || !B || !C || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        B[i] = 0;
        C[i] = 0;
        i++;
    }

    int idx = 0;
    int out = 0;
    int running_sum = 0;

    while (idx < n) {
        int v = A[idx];
        running_sum += v;

        if (out == 0 || v >= B[out - 1]) {
            B[out] = v;
            C[out] = running_sum;
            out++;
        } else {
            int j = out - 1;
            while (j >= 0 && B[j] > v) {
                B[j] -= (B[j] - v) / 2;
                j--;
            }
            C[out - 1] += v;
        }

        idx += stride;
    }

    i = 1;
    while (i < out) {
        C[i] -= C[i - 1];
        i++;
    }

    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_profile(const int *A, int n, int stride, int *B, int *C)
{
    if (!A || !B || !C || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(B + i, vz, vl);
        __riscv_vse32_v_i32m1(C + i, vz, vl);
        i += (int)vl;
    }

    int out = 0;
    int running_sum = 0;
    int idx = 0;
    while (idx < n) {
        int v = A[idx];
        running_sum += v;

        if (out == 0 || v >= B[out - 1]) {
            B[out] = v;
            C[out] = running_sum;
            out++;
        } else {
            int j = out - 1;
            while (j >= 0 && B[j] > v) {
                B[j] -= (B[j] - v) / 2;
                j--;
            }
            C[out - 1] += v;
        }

        idx += stride;
    }

    i = 1;
    while (i < out) {
        C[i] -= C[i - 1];
        i++;
    }

    return out;
}
