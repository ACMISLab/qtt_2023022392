/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5475
 * Dataset record id: teacher::codenet_d9b43ebf81ccd594_simple_seed::grounded_direct_v1
 * sample_id: codenet_d9b43ebf81ccd594_simple_seed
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
int is(int n, const int *divisors, int count){
    int prime = n > 1;
    for (int i = 0; i < count; ++i) {
        int d = divisors[i];
        int in_range = (d > 1) && (d <= n / d);
        int divisible = in_range && (n % d == 0);
        prime = prime && !divisible;
    }
    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is(int n, const int *divisors, int count)
{
    int prime = (n > 1);
    if (!prime || count <= 0) {
        return prime;
    }

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(divisors + i), vl);
        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vd, 1, vl);

        if (__riscv_vcpop_m_b32(m_gt1, vl)) {
            vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
            vint32m1_t vdiv = __riscv_vdiv_vv_i32m1_m(m_gt1, vn, vd, vl);

            vbool32_t m_le = __riscv_vmsle_vv_i32m1_b32(vd, vdiv, vl);
            vbool32_t m_inrange = __riscv_vmand_mm_b32(m_gt1, m_le, vl);

            if (__riscv_vcpop_m_b32(m_inrange, vl)) {
                vint32m1_t vrem = __riscv_vrem_vv_i32m1_m(m_inrange, vn, vd, vl);
                vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t m_div = __riscv_vmand_mm_b32(m_inrange, m_rem0, vl);

                if (__riscv_vcpop_m_b32(m_div, vl)) {
                    prime = 0;
                    break;
                }
            }
        }

        i += (int)vl;
    }

    return prime;
}
