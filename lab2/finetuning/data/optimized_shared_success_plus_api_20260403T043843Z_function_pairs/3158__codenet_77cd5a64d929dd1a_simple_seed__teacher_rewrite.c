/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3158
 * Dataset record id: teacher::codenet_77cd5a64d929dd1a_simple_seed::grounded_direct_v1
 * sample_id: codenet_77cd5a64d929dd1a_simple_seed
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
void sieve_mark_composites(int n, unsigned char *restrict bIsPrime) {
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
void sieve_mark_composites(int n, unsigned char *restrict bIsPrime)
{
    for (int i = 2; (int64_t)i * (int64_t)i < (int64_t)n; ++i) {
        if (bIsPrime[i]) {
            int64_t base64 = (int64_t)i * (int64_t)i;
            if (base64 >= (int64_t)n) continue;

            int64_t remaining = (((int64_t)n - 1) - base64) / (int64_t)i + 1;
            int64_t j = base64;
            long byte_stride = (long)i;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1(bIsPrime + j, byte_stride, vzero, vl);
                j += (int64_t)vl * (int64_t)i;
                remaining -= (int64_t)vl;
            }
        }
    }
}
