/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6374
 * Dataset record id: teacher::codenet_90dbe1f63960f91c_simple_seed::skeleton_first_v1
 * sample_id: codenet_90dbe1f63960f91c_simple_seed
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
void sieve_mark_step(unsigned char *is_prime, int n, int factor) {
    int valid = factor > 1;
    for (int i = 0; i < n; ++i) {
        is_prime[i] = (unsigned char)(is_prime[i] && i > 1 && (!valid || i == factor || (i % factor != 0)));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_step(unsigned char *is_prime, int n, int factor)
{
    if (n <= 0) return;

    if (n > 0) is_prime[0] = 0;
    if (n > 1) is_prime[1] = 0;

    for (int i = 2; i < n;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(is_prime + i), vl);
        vbool8_t m = __riscv_vmsne_vx_u8m1_b8(v, (uint8_t)0, vl);
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
        vuint8m1_t vout = __riscv_vmerge_vxm_u8m1(vzero, (uint8_t)1, m, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(is_prime + i), vout, vl);
        i += (int)vl;
    }

    if (factor > 1) {
        int64_t step = (int64_t)factor;
        int64_t k = step + step;
        while (k < (int64_t)n) {
            int remaining = n - (int)k;
            int cnt = (remaining + factor - 1) / factor;
            size_t vl = __riscv_vsetvl_e8m1((size_t)cnt);
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)(is_prime + (int)k), (ptrdiff_t)factor, vzero, vl);
            k += step * (int64_t)vl;
        }
    }
}
