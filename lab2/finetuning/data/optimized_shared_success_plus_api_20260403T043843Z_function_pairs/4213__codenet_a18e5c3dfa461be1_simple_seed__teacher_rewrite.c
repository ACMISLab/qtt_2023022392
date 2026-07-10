/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4213
 * Dataset record id: teacher::codenet_a18e5c3dfa461be1_simple_seed::grounded_direct_v1
 * sample_id: codenet_a18e5c3dfa461be1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void simple_seed_prime_prefix(int max, unsigned char *isPrime, int *cnt) {
    if (max >= 0) cnt[0] = 0;
    if (max >= 1) cnt[1] = 0;
    for (int i = 2; i <= max; ++i) {
        if (isPrime[i]) {
            cnt[i] = cnt[i - 1] + 1;
            for (int j = i + i; j <= max; j += i) {
                isPrime[j] = 0;
            }
        } else {
            cnt[i] = cnt[i - 1];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_prime_prefix(int max, unsigned char *isPrime, int *cnt)
{
    if (max < 0) return;

    cnt[0] = 0;
    if (max >= 1) cnt[1] = 0;

    int i = 2;
    while (i <= max) {
        if (isPrime[i]) {
            cnt[i] = cnt[i - 1] + 1;
            int j0 = i + i;
            if (j0 <= max) {
                int count = ((max - j0) / i) + 1;
                unsigned char *p = isPrime + j0;
                ptrdiff_t stride = (ptrdiff_t)i;
                while (count > 0) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)count);
                    vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                    __riscv_vsse8_v_u8m1((uint8_t *)p, stride, vzero, vl);
                    count -= (int)vl;
                    p += (ptrdiff_t)vl * stride;
                }
            }
            ++i;
        } else {
            int start = i;
            while (i <= max && !isPrime[i]) ++i;

            int prev = cnt[start - 1];
            int n = i - start;
            int idx = start;
            while (n > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)n);
                vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)prev, vl);
                __riscv_vse32_v_i32m1((int32_t *)(cnt + idx), v, vl);
                idx += (int)vl;
                n -= (int)vl;
            }
        }
    }
}
