/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5286
 * Dataset record id: teacher::codenet_d20182590b0bd9f5_simple_seed::grounded_direct_v1
 * sample_id: codenet_d20182590b0bd9f5_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void sieve_prefix_count(int N, int *restrict k, unsigned char *restrict isP)
{
    if (N <= 0) return;
    k[0] = 0;
    isP[0] = 0;
    if (N == 1) return;
    k[1] = 0;
    isP[1] = 0;

    for (int i = 2; i < N; ++i) {
        isP[i] = 1;
    }

    for (int i = 2; i < N; ++i) {
        k[i] = k[i - 1];
        if (isP[i]) {
            k[i]++;
            for (int j = i + i; j < N; j += i) {
                isP[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_prefix_count(int N, int *restrict k, unsigned char *restrict isP)
{
    if (N <= 0) {
        return;
    }

    k[0] = 0;
    isP[0] = 0;
    if (N == 1) {
        return;
    }

    k[1] = 0;
    isP[1] = 0;
    if (N == 2) {
        return;
    }

    int idx = 2;
    while (idx < N) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(N - idx));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)isP + idx, vone, vl);
        idx += (int)vl;
    }

    for (int i = 2; i < N; ++i) {
        int prev = k[i - 1];
        k[i] = prev;

        if (isP[i]) {
            k[i] = prev + 1;

            int j = i + i;
            if (j >= N) {
                continue;
            }

            ptrdiff_t stride_b = (ptrdiff_t)i;
            int remaining = ((N - 1) - j) / i + 1;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)isP + j, stride_b, vzero, vl);

                j += (int)vl * i;
                remaining -= (int)vl;
            }
        }
    }
}
