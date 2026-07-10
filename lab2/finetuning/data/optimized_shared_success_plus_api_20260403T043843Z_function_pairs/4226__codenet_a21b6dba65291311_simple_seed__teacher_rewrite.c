/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4226
 * Dataset record id: teacher::codenet_a21b6dba65291311_simple_seed::grounded_direct_v1
 * sample_id: codenet_a21b6dba65291311_simple_seed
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
int check_no_odd_divisor(int x, const int *divisors, int divisor_count) {
    int flag = (x >= 2);
    for (int i = 0; i < divisor_count; ++i) {
        int d = divisors[i];
        int in_range = (d >= 3) && ((d & 1) == 1) && (d <= x / d);
        int divides = in_range && (x % d == 0);
        flag = flag && !divides;
    }
    return flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_no_odd_divisor(int x, const int *divisors, int divisor_count)
{
    int flag = (x >= 2);
    if (!flag || divisor_count <= 0) {
        return flag;
    }

    const int32_t *p = (const int32_t *)divisors;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)divisor_count);

    vuint32m1_t vfound = __riscv_vmv_v_x_u32m1(0, vlmax);
    vint32m1_t vx = __riscv_vmv_v_x_i32m1(x, vlmax);

    for (int i = 0; i < divisor_count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(divisor_count - i));
        vint32m1_t vd = __riscv_vle32_v_i32m1(p + i, vl);

        vbool32_t m_ge3 = __riscv_vmsge_vx_i32m1_b32(vd, 3, vl);
        vint32m1_t vlow = __riscv_vand_vx_i32m1(vd, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vlow, 0, vl);

        vint32m1_t vq = __riscv_vdiv_vv_i32m1(vx, vd, vl);
        vbool32_t m_le = __riscv_vmsle_vv_i32m1_b32(vd, vq, vl);

        vbool32_t m_in = __riscv_vmand_mm_b32(m_ge3, m_odd, vl);
        m_in = __riscv_vmand_mm_b32(m_in, m_le, vl);

        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vq, vd, vl);
        vint32m1_t vrem = __riscv_vsub_vv_i32m1(vx, vprod, vl);
        vbool32_t m_r0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        vbool32_t m_div = __riscv_vmand_mm_b32(m_in, m_r0, vl);

        vuint32m1_t vone = __riscv_vmv_v_x_u32m1(0, vl);
        vone = __riscv_vmerge_vxm_u32m1(vone, 1u, m_div, vl);
        vfound = __riscv_vor_vv_u32m1(vfound, vone, vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t vrsum = __riscv_vredsum_vs_u32m1_u32m1(vfound, vzero, vlmax);
    uint32_t any = __riscv_vmv_x_s_u32m1_u32(vrsum);
    return any ? 0 : 1;
}
