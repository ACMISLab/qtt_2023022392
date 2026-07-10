/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3668
 * Dataset record id: teacher::codenet_8c9491f352d45dc1_simple_seed::grounded_direct_v1
 * sample_id: codenet_8c9491f352d45dc1_simple_seed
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
void simple_seed_sieve(int n, _Bool *restrict prime) {
    for (int i = 0; i <= n; ++i) {
        prime[i] = 1;
    }
    if (n >= 0) {
        prime[0] = 0;
    }
    if (n >= 1) {
        prime[1] = 0;
    }
    for (int i = 2; i <= n; ++i) {
        if (prime[i]) {
            for (int j = i * 2; j <= n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_sieve(int n, _Bool *restrict prime)
{
    if (n < 0) {
        return;
    }

    unsigned char *p = (unsigned char *)prime;
    const size_t total = (size_t)n + 1;

    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e8m1(total - idx);
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1(p + idx, vone, vl);
        idx += vl;
    }

    p[0] = 0;
    if (n >= 1) {
        p[1] = 0;
    }

    for (int i = 2; i <= n; ++i) {
        if (p[i]) {
            size_t j = (size_t)i + (size_t)i;
            const ptrdiff_t stride_b = (ptrdiff_t)i;
            while (j <= (size_t)n) {
                size_t remain = ((size_t)n - j) / (size_t)i + 1;
                size_t vl = __riscv_vsetvl_e8m1(remain);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1(p + j, stride_b, vzero, vl);
                j += vl * (size_t)i;
            }
        }
    }
}
