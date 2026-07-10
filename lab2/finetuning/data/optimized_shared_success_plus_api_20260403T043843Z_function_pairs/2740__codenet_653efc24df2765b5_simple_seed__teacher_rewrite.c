/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2740
 * Dataset record id: teacher::codenet_653efc24df2765b5_simple_seed::grounded_direct_v1
 * sample_id: codenet_653efc24df2765b5_simple_seed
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
int mark_four_neighbors(const char *grid, int *count, int h, int w, int idx, int cnt) {
    int r = idx / w;
    int c = idx % w;
    for (int i = 0; i < 4; ++i) {
        int nh = r + (i == 0) - (i == 1);
        int nw = c + (i == 2) - (i == 3);
        if (nh < 0 || nh >= h || nw < 0 || nw >= w) {
            continue;
        }
        int nidx = nh * w + nw;
        if (count[nidx] >= 0 || grid[nidx] == 'X') {
            continue;
        }
        count[nidx] = cnt;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_four_neighbors(const char *grid, int *count, int h, int w, int idx, int cnt)
{
    int r = idx / w;
    int c = idx % w;

    static const int32_t dh[4] = {1, -1, 0, 0};
    static const int32_t dw[4] = {0, 0, 1, -1};

    int base = 0;
    while (base < 4) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(4 - base));

        vint32m4_t vdh = __riscv_vle32_v_i32m4(dh + base, vl);
        vint32m4_t vdw = __riscv_vle32_v_i32m4(dw + base, vl);

        vint32m4_t vr = __riscv_vmv_v_x_i32m4((int32_t)r, vl);
        vint32m4_t vc = __riscv_vmv_v_x_i32m4((int32_t)c, vl);

        vint32m4_t vnh = __riscv_vadd_vv_i32m4(vr, vdh, vl);
        vint32m4_t vnw = __riscv_vadd_vv_i32m4(vc, vdw, vl);

        vbool8_t m_in = __riscv_vmand_mm_b8(__riscv_vmsge_vx_i32m4_b8(vnh, 0, vl),
                                            __riscv_vmslt_vx_i32m4_b8(vnh, h, vl), vl);
        m_in = __riscv_vmand_mm_b8(m_in, __riscv_vmsge_vx_i32m4_b8(vnw, 0, vl), vl);
        m_in = __riscv_vmand_mm_b8(m_in, __riscv_vmslt_vx_i32m4_b8(vnw, w, vl), vl);

        vint32m4_t vtmp = __riscv_vmul_vx_i32m4(vnh, (int32_t)w, vl);
        vint32m4_t vnidx = __riscv_vadd_vv_i32m4(vtmp, vnw, vl);

        vint32m4_t vzero_i = __riscv_vmv_v_x_i32m4(0, vl);
        vnidx = __riscv_vmerge_vvm_i32m4(vnidx, vzero_i, m_in, vl);

        vuint32m4_t vnidx_u = __riscv_vreinterpret_v_i32m4_u32m4(vnidx);
        vuint32m4_t off_count = __riscv_vsll_vx_u32m4(vnidx_u, 2, vl);

        vint32m4_t vcount = __riscv_vloxei32_v_i32m4((const int32_t *)(const void *)count, off_count, vl);
        vint8m1_t vgrid = __riscv_vloxei32_v_i8m1((const int8_t *)(const void *)grid, vnidx_u, vl);

        vbool8_t m_cnt_neg = __riscv_vmslt_vx_i32m4_b8(vcount, 0, vl);
        vbool8_t m_not_x = __riscv_vmnot_m_b8(__riscv_vmseq_vx_i8m1_b8(vgrid, (int8_t)'X', vl), vl);

        vbool8_t m_upd = __riscv_vmand_mm_b8(m_in, m_cnt_neg, vl);
        m_upd = __riscv_vmand_mm_b8(m_upd, m_not_x, vl);

        vint32m4_t vcnt = __riscv_vmv_v_x_i32m4((int32_t)cnt, vl);
        __riscv_vsoxei32_v_i32m4_m(m_upd, (int32_t *)(void *)count, off_count, vcnt, vl);

        base += (int)vl;
    }

    return cnt;
}
