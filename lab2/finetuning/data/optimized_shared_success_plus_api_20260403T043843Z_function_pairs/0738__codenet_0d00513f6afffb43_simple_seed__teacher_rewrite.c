/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0738
 * Dataset record id: teacher::codenet_0d00513f6afffb43_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d00513f6afffb43_simple_seed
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
void mark_primes_simple(int n, _Bool *restrict bIsPrime) {
    for (int i = 0; i < n; ++i) {
        bIsPrime[i] = (i & 1) != 0;
    }
    if (n > 1) bIsPrime[1] = 0;
    if (n > 2) bIsPrime[2] = 1;

    for (int i = 2; i * i < n; ++i) {
        if (bIsPrime[i]) {
            for (int j = i * i; j < n; j += i) {
                bIsPrime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_primes_simple(int n, _Bool *restrict bIsPrime)
{
    if (n <= 0) return;

    uint8_t *p = (uint8_t *)(void *)bIsPrime;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t v = __riscv_vid_v_u8m8(vl);
        v = __riscv_vand_vx_u8m8(v, 1, vl);
        if (i & 1) {
            v = __riscv_vxor_vx_u8m8(v, 1, vl);
        }
        __riscv_vse8_v_u8m8(p + i, v, vl);
        i += (int)vl;
    }

    if (n > 1) p[1] = 0;
    if (n > 2) p[2] = 1;

    for (int i = 2; i * i < n; ++i) {
        if (p[i]) {
            int j = i * i;
            ptrdiff_t stride_bytes = (ptrdiff_t)i;

            while (j < n) {
                size_t remaining = (size_t)((n - 1 - j) / i + 1);
                size_t vl = __riscv_vsetvl_e8m8(remaining);
                vuint8m8_t vzero = __riscv_vmv_v_x_u8m8(0, vl);
                __riscv_vsse8_v_u8m8(p + j, stride_bytes, vzero, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
