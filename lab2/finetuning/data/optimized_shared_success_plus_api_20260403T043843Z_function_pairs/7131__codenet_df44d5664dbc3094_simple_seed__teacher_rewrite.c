/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7131
 * Dataset record id: teacher::codenet_df44d5664dbc3094_simple_seed::grounded_direct_v1
 * sample_id: codenet_df44d5664dbc3094_simple_seed
 * split: val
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
int mark_neighbors(int x, int y, int cols, const char *s, unsigned char *vis) {
    int added = 0;
    for (int i = 0; i < 4; ++i) {
        int X = x + (i == 0) - (i == 1);
        int Y = y + (i == 2) - (i == 3);
        int idx = X * cols + Y;
        char c = s[idx];
        if (!vis[idx] && (c == 'S' || c == '.' || (c >= '1' && c <= '9'))) {
            vis[idx] = 1;
            ++added;
        }
    }
    return added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_neighbors(int x, int y, int cols, const char *s, unsigned char *vis)
{
    int32_t Xs[4];
    int32_t Ys[4];

    for (int i = 0; i < 4; ++i) {
        Xs[i] = (int32_t)(x + (i == 0) - (i == 1));
        Ys[i] = (int32_t)(y + (i == 2) - (i == 3));
    }

    size_t vl = __riscv_vsetvl_e32m4(4u);
    vint32m4_t vX = __riscv_vle32_v_i32m4(Xs, vl);
    vint32m4_t vY = __riscv_vle32_v_i32m4(Ys, vl);
    vint32m4_t vBase = __riscv_vmul_vx_i32m4(vX, (int32_t)cols, vl);
    vint32m4_t vIdx_i32 = __riscv_vadd_vv_i32m4(vBase, vY, vl);
    vuint32m4_t vIdx = __riscv_vreinterpret_v_i32m4_u32m4(vIdx_i32);

    const unsigned char *su = (const unsigned char *)s;
    vuint8m1_t vC = __riscv_vluxei32_v_u8m1(su, vIdx, vl);
    vuint8m1_t vVis = __riscv_vluxei32_v_u8m1(vis, vIdx, vl);

    vbool8_t m_unvis = __riscv_vmseq_vx_u8m1_b8(vVis, 0u, vl);
    vbool8_t m_s = __riscv_vmseq_vx_u8m1_b8(vC, (uint8_t)'S', vl);
    vbool8_t m_dot = __riscv_vmseq_vx_u8m1_b8(vC, (uint8_t)'.', vl);
    vbool8_t m_ge1 = __riscv_vmsgeu_vx_u8m1_b8(vC, (uint8_t)'1', vl);
    vbool8_t m_le9 = __riscv_vmsleu_vx_u8m1_b8(vC, (uint8_t)'9', vl);
    vbool8_t m_19 = __riscv_vmand_mm_b8(m_ge1, m_le9, vl);
    vbool8_t m_ok = __riscv_vmor_mm_b8(__riscv_vmor_mm_b8(m_s, m_dot, vl), m_19, vl);
    vbool8_t m_new = __riscv_vmand_mm_b8(m_unvis, m_ok, vl);

    if (__riscv_vcpop_m_b8(m_new, vl) != 0) {
        vuint8m1_t vOnes = __riscv_vmv_v_x_u8m1(1u, vl);
        __riscv_vsuxei32_v_u8m1_m(m_new, vis, vIdx, vOnes, vl);
    }

    return (int)__riscv_vcpop_m_b8(m_new, vl);
}
