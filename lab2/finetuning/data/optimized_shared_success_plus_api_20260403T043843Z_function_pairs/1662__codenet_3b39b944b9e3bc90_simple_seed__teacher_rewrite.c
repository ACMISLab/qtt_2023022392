/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1662
 * Dataset record id: teacher::codenet_3b39b944b9e3bc90_simple_seed::grounded_direct_v1
 * sample_id: codenet_3b39b944b9e3bc90_simple_seed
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
int is_prime_from_divisors(int n, const int *divisors, int count) {
    int res = n > 1;
    for (int i = 0; i < count; ++i) {
        int d = divisors[i];
        int hit = (d >= 2) && (d * d <= n) && (n % d == 0);
        res = res && !hit;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_divisors(int n, const int *divisors, int count)
{
    if (n <= 1) return 0;
    if (count <= 0) return 1;

    const int32_t *div32 = (const int32_t *)divisors;

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vn = __riscv_vmv_v_x_i32m1((int32_t)n, vl);
    vint32m1_t vany = vzero;

    for (int i = 0; i < count; i += (int)vl) {
        size_t remaining = (size_t)(count - i);
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        vint32m1_t vd = __riscv_vle32_v_i32m1_m(m_active, div32 + i, vl);

        vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(vd, 2, vl);
        vint32m1_t vdd = __riscv_vmul_vv_i32m1(vd, vd, vl);
        vbool32_t m_dd_le_n = __riscv_vmsle_vx_i32m1_b32(vdd, (int32_t)n, vl);

        vbool32_t m_ok = __riscv_vmand_mm_b32(m_active, m_ge2, vl);
        m_ok = __riscv_vmand_mm_b32(m_ok, m_dd_le_n, vl);

        vint32m1_t vrem = __riscv_vrem_vv_i32m1_m(m_ok, vn, vd, vl);
        vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        vbool32_t m_hit = __riscv_vmand_mm_b32(m_ok, m_rem0, vl);

        vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vzero, 1, m_hit, vl);
        vany = __riscv_vor_vv_i32m1(vany, vhit, vl);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vany, vzero, vl);
    int32_t any = __riscv_vmv_x_s_i32m1_i32(vsum);
    return (any == 0);
}
