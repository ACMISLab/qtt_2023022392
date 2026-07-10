/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5321
 * Dataset record id: teacher::codenet_d37380f0120a4c9c_simple_seed::grounded_direct_v1
 * sample_id: codenet_d37380f0120a4c9c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int clear_three_in_row(int h, const int table[restrict static 1][5], int table_cp[restrict static 1][5]) {
    int flag = 0;
    for (int i = h; i >= 0; --i) {
        for (int j = 1; j < 4; ++j) {
            int v = table[i][j];
            int match = (v != 0) && (table[i][j - 1] == v) && (v == table[i][j + 1]);
            flag |= match;
            table_cp[i][j - 1] = match ? 0 : table_cp[i][j - 1];
            table_cp[i][j] = match ? 0 : table_cp[i][j];
            table_cp[i][j + 1] = match ? 0 : table_cp[i][j + 1];
        }
    }
    return flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_three_in_row(int h, const int table[restrict static 1][5], int table_cp[restrict static 1][5])
{
    if (h < 0) {
        return 0;
    }

    const size_t vl = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const ptrdiff_t row_stride = -(ptrdiff_t)(5 * (ptrdiff_t)sizeof(int32_t));

    vuint32m1_t vflag = __riscv_vmv_v_x_u32m1(0, vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    for (int i = h; i >= 0; i -= (int)vl) {
        size_t remaining = (size_t)i + 1u;
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        const int32_t *t0 = (const int32_t *)&table[i][0];
        const int32_t *t1 = (const int32_t *)&table[i][1];
        const int32_t *t2 = (const int32_t *)&table[i][2];
        const int32_t *t3 = (const int32_t *)&table[i][3];
        const int32_t *t4 = (const int32_t *)&table[i][4];

        vint32m1_t v0 = __riscv_vlse32_v_i32m1_m(m_valid, t0, row_stride, vl);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1_m(m_valid, t1, row_stride, vl);
        vint32m1_t v2 = __riscv_vlse32_v_i32m1_m(m_valid, t2, row_stride, vl);
        vint32m1_t v3 = __riscv_vlse32_v_i32m1_m(m_valid, t3, row_stride, vl);
        vint32m1_t v4 = __riscv_vlse32_v_i32m1_m(m_valid, t4, row_stride, vl);

        vbool32_t m1 = __riscv_vmsne_vx_i32m1_b32(v1, 0, vl);
        m1 = __riscv_vmand_mm_b32(m1, __riscv_vmseq_vv_i32m1_b32(v0, v1, vl), vl);
        m1 = __riscv_vmand_mm_b32(m1, __riscv_vmseq_vv_i32m1_b32(v2, v1, vl), vl);
        m1 = __riscv_vmand_mm_b32(m1, m_valid, vl);

        vbool32_t m2 = __riscv_vmsne_vx_i32m1_b32(v2, 0, vl);
        m2 = __riscv_vmand_mm_b32(m2, __riscv_vmseq_vv_i32m1_b32(v1, v2, vl), vl);
        m2 = __riscv_vmand_mm_b32(m2, __riscv_vmseq_vv_i32m1_b32(v3, v2, vl), vl);
        m2 = __riscv_vmand_mm_b32(m2, m_valid, vl);

        vbool32_t m3 = __riscv_vmsne_vx_i32m1_b32(v3, 0, vl);
        m3 = __riscv_vmand_mm_b32(m3, __riscv_vmseq_vv_i32m1_b32(v2, v3, vl), vl);
        m3 = __riscv_vmand_mm_b32(m3, __riscv_vmseq_vv_i32m1_b32(v4, v3, vl), vl);
        m3 = __riscv_vmand_mm_b32(m3, m_valid, vl);

        vbool32_t mcol0 = m1;
        vbool32_t mcol1 = __riscv_vmor_mm_b32(m1, m2, vl);
        vbool32_t mcol2 = __riscv_vmor_mm_b32(mcol1, m3, vl);
        vbool32_t mcol3 = __riscv_vmor_mm_b32(m2, m3, vl);
        vbool32_t mcol4 = m3;

        int32_t *cp0 = (int32_t *)&table_cp[i][0];
        int32_t *cp1 = (int32_t *)&table_cp[i][1];
        int32_t *cp2 = (int32_t *)&table_cp[i][2];
        int32_t *cp3 = (int32_t *)&table_cp[i][3];
        int32_t *cp4 = (int32_t *)&table_cp[i][4];

        __riscv_vsse32_v_i32m1_m(mcol0, cp0, row_stride, vzero, vl);
        __riscv_vsse32_v_i32m1_m(mcol1, cp1, row_stride, vzero, vl);
        __riscv_vsse32_v_i32m1_m(mcol2, cp2, row_stride, vzero, vl);
        __riscv_vsse32_v_i32m1_m(mcol3, cp3, row_stride, vzero, vl);
        __riscv_vsse32_v_i32m1_m(mcol4, cp4, row_stride, vzero, vl);

        vbool32_t many = __riscv_vmor_mm_b32(__riscv_vmor_mm_b32(m1, m2, vl), m3, vl);
        vuint32m1_t vbits = __riscv_vmv_v_x_u32m1(0, vl);
        vbits = __riscv_vadd_vx_u32m1_m(many, vbits, 1u, vl);
        vflag = __riscv_vor_vv_u32m1(vflag, vbits, vl);
    }

    vbool32_t mflag = __riscv_vmsne_vx_u32m1_b32(vflag, 0u, vl);
    unsigned long cnt = __riscv_vcpop_m_b32(mflag, vl);
    return cnt ? 1 : 0;
}
