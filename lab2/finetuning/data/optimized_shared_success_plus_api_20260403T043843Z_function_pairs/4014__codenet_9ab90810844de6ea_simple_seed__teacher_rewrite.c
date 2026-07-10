/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4014
 * Dataset record id: teacher::codenet_9ab90810844de6ea_simple_seed::grounded_direct_v1
 * sample_id: codenet_9ab90810844de6ea_simple_seed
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
int simple_seed_primes(int n, int *restrict prime, _Bool *restrict bprime) {
    int psize = 0;
    for (int i = 0; i <= n; ++i) {
        bprime[i] = 1;
    }
    if (n >= 0) bprime[0] = 0;
    if (n >= 1) bprime[1] = 0;

    for (int i = 2; i <= n; ++i) {
        if (bprime[i]) {
            prime[psize++] = i;
            for (int j = i + i; j <= n; j += i) {
                bprime[j] = 0;
            }
        }
    }
    return psize;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_primes(int n, int *restrict prime, _Bool *restrict bprime) {
    int psize = 0;
    if (n < 0) {
        return 0;
    }

    uint8_t *bp = (uint8_t *)bprime;
    size_t len = (size_t)n + 1;

    size_t idx = 0;
    while (idx < len) {
        size_t vl = __riscv_vsetvl_e8m1(len - idx);
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1(bp + idx, vone, vl);
        idx += vl;
    }

    bp[0] = 0;
    if (n >= 1) {
        bp[1] = 0;
    }

    for (int i = 2; i <= n; ++i) {
        if (bp[i]) {
            prime[psize++] = i;

            int j = i + i;
            if (j > n) {
                continue;
            }

            int count = (n - j) / i + 1;
            uint8_t *base = bp + j;
            ptrdiff_t stride_b = (ptrdiff_t)i;

            while (count > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)count);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1(base, stride_b, vzero, vl);
                base += vl * (size_t)stride_b;
                count -= (int)vl;
            }
        }
    }

    return psize;
}
