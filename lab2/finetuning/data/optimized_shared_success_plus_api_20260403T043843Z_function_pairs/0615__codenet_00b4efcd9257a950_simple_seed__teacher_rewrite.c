/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0615
 * Dataset record id: teacher::codenet_00b4efcd9257a950_simple_seed::grounded_direct_v1
 * sample_id: codenet_00b4efcd9257a950_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int bfs_relax_four(int *dis, const char *fld, int rows, int cols, int idx, int inf) {
    int h = idx / cols;
    int w = idx % cols;
    int base = dis[idx];
    int updated = 0;
    for (int k = 0; k < 4; ++k) {
        int nh = h + (k == 1) - (k == 0);
        int nw = w + (k == 3) - (k == 2);
        int nidx = nh * cols + nw;
        if (nh >= 0 && nh < rows && nw >= 0 && nw < cols && fld[nidx] != 'X' && dis[nidx] == inf) {
            dis[nidx] = base + 1;
            ++updated;
        }
    }
    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_relax_four(int *dis, const char *fld, int rows, int cols, int idx, int inf)
{
    int h = idx / cols;
    int w = idx % cols;
    int base = dis[idx];

    const int32_t dh[4] = { -1, 1, 0, 0 };
    const int32_t dw[4] = { 0, 0, -1, 1 };

    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t vdh = __riscv_vle32_v_i32m1(dh, vl);
    vint32m1_t vdw = __riscv_vle32_v_i32m1(dw, vl);

    vint32m1_t vnh = __riscv_vadd_vx_i32m1(vdh, (int32_t)h, vl);
    vint32m1_t vnw = __riscv_vadd_vx_i32m1(vdw, (int32_t)w, vl);

    vbool32_t m_h_ge0 = __riscv_vmsge_vx_i32m1_b32(vnh, 0, vl);
    vbool32_t m_h_lt = __riscv_vmslt_vx_i32m1_b32(vnh, (int32_t)rows, vl);
    vbool32_t m_w_ge0 = __riscv_vmsge_vx_i32m1_b32(vnw, 0, vl);
    vbool32_t m_w_lt = __riscv_vmslt_vx_i32m1_b32(vnw, (int32_t)cols, vl);

    vbool32_t m_inb = __riscv_vmand_mm_b32(m_h_ge0, m_h_lt, vl);
    m_inb = __riscv_vmand_mm_b32(m_inb, m_w_ge0, vl);
    m_inb = __riscv_vmand_mm_b32(m_inb, m_w_lt, vl);

    vint32m1_t vrow = __riscv_vmul_vx_i32m1(vnh, (int32_t)cols, vl);
    vint32m1_t vnidx = __riscv_vadd_vv_i32m1(vrow, vnw, vl);

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t idx_safe = __riscv_vmerge_vvm_i32m1(vzero, vnidx, m_inb, vl);
    const vuint32m1_t idx_u32 = __riscv_vreinterpret_v_i32m1_u32m1(idx_safe);

    size_t vl8 = __riscv_vsetvl_e8mf4(vl);
    vuint8mf4_t vch = __riscv_vluxei32_v_u8mf4_m(m_inb, (const uint8_t *)fld, idx_u32, vl8);
    vbool32_t m_not_x = __riscv_vmsne_vx_u8mf4_b32(vch, (uint8_t)'X', vl8);

    vuint32m1_t off_bytes = __riscv_vsll_vx_u32m1(idx_u32, 2, vl);
    vint32m1_t vdis = __riscv_vluxei32_v_i32m1((const int32_t *)dis, off_bytes, vl);
    vbool32_t m_inf = __riscv_vmseq_vx_i32m1_b32(vdis, (int32_t)inf, vl);

    vbool32_t m_upd = __riscv_vmand_mm_b32(m_inb, m_not_x, vl);
    m_upd = __riscv_vmand_mm_b32(m_upd, m_inf, vl);

    vint32m1_t vnew = __riscv_vmv_v_x_i32m1((int32_t)(base + 1), vl);
    __riscv_vsuxei32_v_i32m1_m(m_upd, (int32_t *)dis, off_bytes, vnew, vl);

    return (int)__riscv_vcpop_m_b32(m_upd, vl);
}
