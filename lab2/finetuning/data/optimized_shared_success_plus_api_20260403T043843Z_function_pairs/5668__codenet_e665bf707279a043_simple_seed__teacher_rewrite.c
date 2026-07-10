/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5668
 * Dataset record id: teacher::codenet_e665bf707279a043_simple_seed::grounded_direct_v1
 * sample_id: codenet_e665bf707279a043_simple_seed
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
void prefix_prime_count(const int *restrict prime, int *restrict cnt, int ccc) {
    if (ccc <= 0) {
        return;
    }
    cnt[0] = prime[0] ? 1 : 0;
    for (int i = 1; i < ccc; ++i) {
        cnt[i] = cnt[i - 1] + (prime[i] ? 1 : 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prefix_prime_count(const int *restrict prime, int *restrict cnt, int ccc)
{
    if (ccc <= 0) {
        return;
    }

    int32_t carry = 0;
    for (int i = 0; i < ccc; i += (int)__riscv_vsetvl_e32m1((size_t)(ccc - i))) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(ccc - i));

        vint32m1_t vprime = __riscv_vle32_v_i32m1((const int32_t *)(prime + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vprime, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);

        vint32m1_t vsum = vone;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t vshifted = __riscv_vslideup_vx_i32m1(vzero, vsum, shift, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vshifted, vl);
        }

        vint32m1_t vout = __riscv_vadd_vx_i32m1(vsum, carry, vl);
        __riscv_vse32_v_i32m1((int32_t *)(cnt + i), vout, vl);

        int32_t chunk_sum =
            __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vsum, vl - 1, vl));
        carry += chunk_sum;
    }
}
