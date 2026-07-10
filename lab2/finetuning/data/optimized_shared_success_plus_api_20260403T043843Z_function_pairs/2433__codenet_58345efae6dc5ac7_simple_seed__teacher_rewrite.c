/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2433
 * Dataset record id: teacher::codenet_58345efae6dc5ac7_simple_seed::grounded_direct_v1
 * sample_id: codenet_58345efae6dc5ac7_simple_seed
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
void mark_primes(_Bool *prime, int maxnum) {
    for (int i = 2; i < maxnum; ++i)
        prime[i] = 1;
    for (int i = 2; i * i < maxnum; ++i) {
        if (prime[i]) {
            for (int j = i * i; j < maxnum; j += i)
                prime[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_primes(_Bool *prime, int maxnum)
{
    if (maxnum <= 2) return;

    uint8_t *pbytes = (uint8_t *)prime;
    int i = 2;
    while (i < maxnum) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(maxnum - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1(pbytes + i, vone, vl);
        i += (int)vl;
    }

    for (int i = 2; (long long)i * (long long)i < (long long)maxnum; ++i) {
        if (prime[i]) {
            const ptrdiff_t stride = (ptrdiff_t)i;
            int j = i * i;
            while (j < maxnum) {
                int remaining = (maxnum - j + i - 1) / i;
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1(pbytes + j, stride, vzero, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
