/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1348
 * Dataset record id: teacher::codenet_306c53679a167015_simple_seed::grounded_direct_v1
 * sample_id: codenet_306c53679a167015_simple_seed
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
void build_num_prime(const int *is_prime, int *num_prime, int n) {
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        cnt += (i > 1 && is_prime[i] != 0);
        num_prime[i] = cnt;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_num_prime(const int *is_prime, int *num_prime, int n)
{
    int cnt = 0;
    if (n <= 0) return;

    int i = 0;
    if (i < n) {
        num_prime[i++] = 0;
    }
    if (i < n) {
        num_prime[i++] = 0;
    }

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(is_prime + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vin, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vind = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);

        vint32m1_t vprefix = vind;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vprefix, off, vl);
            vprefix = __riscv_vadd_vv_i32m1(vprefix, vshift, vl);
        }

        vint32m1_t vout = __riscv_vadd_vx_i32m1(vprefix, (int32_t)cnt, vl);
        __riscv_vse32_v_i32m1((int32_t *)(num_prime + i), vout, vl);

        cnt = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vout, (size_t)(vl - 1), vl));
        i += (int)vl;
    }
}
