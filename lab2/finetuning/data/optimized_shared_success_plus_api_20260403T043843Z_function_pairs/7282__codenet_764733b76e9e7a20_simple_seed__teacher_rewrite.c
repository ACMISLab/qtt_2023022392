/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7282
 * Dataset record id: teacher::codenet_764733b76e9e7a20_simple_seed::grounded_direct_v1
 * sample_id: codenet_764733b76e9e7a20_simple_seed
 * split: test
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
void build_prime_sieve(int *restrict prime, int max) {
    for (int i = 0; i < max; ++i) {
        prime[i] = 1;
    }
    if (max > 0) prime[0] = 0;
    if (max > 1) prime[1] = 0;

    for (int i = 2; i * i < max; ++i) {
        if (prime[i]) {
            for (int j = i * i; j < max; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_sieve(int *restrict prime, int max)
{
    if (max <= 0) return;

    int32_t *p = (int32_t *)prime;

    for (int i = 0; i < max; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p + i, vone, vl);
        i += (int)vl;
    }

    p[0] = 0;
    if (max > 1) p[1] = 0;

    for (int i = 2; (long long)i * (long long)i < (long long)max; ++i) {
        if (p[i]) {
            long long start_ll = (long long)i * (long long)i;
            if (start_ll >= (long long)max) continue;
            int start = (int)start_ll;
            int remain = max - start;
            int count = (remain + i - 1) / i;

            for (int k = 0; k < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
                vuint32m1_t vj = __riscv_vmul_vx_u32m1(vk, (uint32_t)i, vl);
                vj = __riscv_vadd_vx_u32m1(vj, (uint32_t)start, vl);
                vuint32m1_t off = __riscv_vsll_vx_u32m1(vj, 2, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsuxei32_v_i32m1(p, off, vzero, vl);
                k += (int)vl;
            }
        }
    }
}
