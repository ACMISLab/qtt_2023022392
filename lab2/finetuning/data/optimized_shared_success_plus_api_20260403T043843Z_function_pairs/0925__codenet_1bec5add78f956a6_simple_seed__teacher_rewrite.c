/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0925
 * Dataset record id: teacher::codenet_1bec5add78f956a6_simple_seed::grounded_direct_v1
 * sample_id: codenet_1bec5add78f956a6_simple_seed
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
int check_prime(int s, const int *divisors, int divisor_count){
    int composite = (s < 2);
    for (int i = 0; i < divisor_count; ++i){
        int d = divisors[i];
        int valid = (d >= 2) && (d <= s / d);
        composite |= valid && (s % d == 0);
    }
    return composite == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_prime(int s, const int *divisors, int divisor_count)
{
    int composite = (s < 2);

    if (divisor_count <= 0) {
        return composite == 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)divisor_count);
    vint32m1_t hit_sum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < divisor_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(divisor_count - i));

        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(divisors + i), vl);
        vint32m1_t vs = __riscv_vmv_v_x_i32m1(s, vl);
        vint32m1_t vq = __riscv_vdiv_vv_i32m1(vs, vd, vl);

        vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(vd, 2, vl);
        vbool32_t m_le_q = __riscv_vmsle_vv_i32m1_b32(vd, vq, vl);
        vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge2, m_le_q, vl);

        vint32m1_t vrem =
            __riscv_vsub_vv_i32m1(vs, __riscv_vmul_vv_i32m1(vq, vd, vl), vl);
        vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        vbool32_t m_hit = __riscv_vmand_mm_b32(m_valid, m_rem0, vl);

        vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_hit, vl);
        hit_sum = __riscv_vadd_vv_i32m1_tu(hit_sum, hit_sum, vhit, vl);

        i += (int)vl;
    }

    vint32m1_t red =
        __riscv_vredsum_vs_i32m1_i32m1(hit_sum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    composite |= (__riscv_vmv_x_s_i32m1_i32(red) != 0);

    return composite == 0;
}
