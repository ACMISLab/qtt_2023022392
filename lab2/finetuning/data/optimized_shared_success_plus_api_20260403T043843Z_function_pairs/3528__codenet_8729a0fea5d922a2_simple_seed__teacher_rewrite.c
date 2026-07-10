/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3528
 * Dataset record id: teacher::codenet_8729a0fea5d922a2_simple_seed::grounded_direct_v1
 * sample_id: codenet_8729a0fea5d922a2_simple_seed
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
void mark_composite_flags(unsigned char *sieve, int MX) {
    sieve[0] = 1;
    sieve[1] = 1;
    for (int i = 2; i * i < MX; ++i) {
        if (!sieve[i]) {
            for (int j = i * i; j < MX; j += i) {
                sieve[j] = 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composite_flags(unsigned char *sieve, int MX)
{
    sieve[0] = 1;
    sieve[1] = 1;

    for (int i = 2; i * i < MX; ++i) {
        if (!sieve[i]) {
            int j = i * i;
            if (j >= MX) continue;

            size_t remaining = (size_t)(((int64_t)MX - 1 - (int64_t)j) / (int64_t)i + 1);
            while (remaining) {
                size_t vl = __riscv_vsetvl_e8m8(remaining);
                vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
                __riscv_vsse8_v_u8m8((uint8_t *)(sieve + j), (ptrdiff_t)i, vone, vl);
                j += i * (int)vl;
                remaining -= vl;
            }
        }
    }
}
