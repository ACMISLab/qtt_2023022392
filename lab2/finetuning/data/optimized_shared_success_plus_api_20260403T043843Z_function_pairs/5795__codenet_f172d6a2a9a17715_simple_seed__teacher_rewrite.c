/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5795
 * Dataset record id: teacher::codenet_f172d6a2a9a17715_simple_seed::grounded_direct_v1
 * sample_id: codenet_f172d6a2a9a17715_simple_seed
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
int isprime(int n, const int *candidates, int candidate_count){
    int prime = (n >= 2);
    for (int i = 0; i < candidate_count; ++i) {
        int d = *(candidates + i);
        prime = prime && !((d >= 2 && d * d <= n) && (n % d == 0));
    }
    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isprime(int n, const int *candidates, int candidate_count)
{
    if (n < 2) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vfound = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < candidate_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(candidate_count - i));

        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(candidates + i), vl);
        vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(vd, 2, vl);

        vint64m2_t d2 = __riscv_vwmul_vv_i64m2(vd, vd, vl);
        vbool32_t m_d2 = __riscv_vmsle_vx_i64m2_b32(d2, (long long)n, vl);
        vbool32_t m_range = __riscv_vmand_mm_b32(m_ge2, m_d2, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vdiv = __riscv_vmerge_vvm_i32m1(vone, vd, m_range, vl);

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vn, vdiv, vl);
        vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        vbool32_t m_div = __riscv_vmand_mm_b32(m_range, m_rem0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vzero, vone, m_div, vl);
        vfound = __riscv_vmax_vv_i32m1(vfound, vcand, vl);

        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vfound, vinit, vlmax);
    int found = __riscv_vmv_x_s_i32m1_i32(vred);
    return found ? 0 : 1;
}
