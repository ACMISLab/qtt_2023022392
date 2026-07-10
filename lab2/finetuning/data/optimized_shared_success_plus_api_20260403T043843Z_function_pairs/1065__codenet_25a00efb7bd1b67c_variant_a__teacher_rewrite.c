/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1065
 * Dataset record id: teacher::codenet_25a00efb7bd1b67c_variant_a::grounded_direct_v1
 * sample_id: codenet_25a00efb7bd1b67c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int frontier_strided_reduce(const int *grid, unsigned char *vis, const int *centers,
                            int center_count, int rows, int cols, int target,
                            int step, int *score_out)
{
    const int dx[4] = {-1, 1, 0, 0};
    const int dy[4] = {0, 0, -1, 1};
    int activated = 0;
    int score = 0;

    if (rows <= 0 || cols <= 0 || center_count <= 0) {
        if (score_out) {
            *score_out = 0;
        }
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    for (int p = 0; p < center_count; p += step) {
        int x = centers[2 * p];
        int y = centers[2 * p + 1];

        for (int k = 0; k < 4; ++k) {
            int xx = x + dx[k];
            int yy = y + dy[k];

            if ((unsigned)xx < (unsigned)rows && (unsigned)yy < (unsigned)cols) {
                int idx = xx * cols + yy;
                int cell = *(grid + idx);
                unsigned char seen = *(vis + idx);

                if (!seen && cell == target) {
                    *(vis + idx) = 1;
                    activated += 1;
                    score += cell + ((xx + yy) & 1);
                } else if (seen && cell != target) {
                    score -= (cell & 1) + 1;
                }
            }
        }
    }

    if (score_out) {
        *score_out = score;
    }
    return activated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int frontier_strided_reduce(const int *grid, unsigned char *vis, const int *centers,
                            int center_count, int rows, int cols, int target,
                            int step, int *score_out)
{
    vuint32m1_t vact_acc;
    vuint32m1_t vscore_acc;

    if (rows <= 0 || cols <= 0 || center_count <= 0) {
        if (score_out) {
            *score_out = 0;
        }
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    size_t vl4 = __riscv_vsetvl_e32m1(4);

    uint32_t dx_u[4] = {(uint32_t)-1, 1u, 0u, 0u};
    uint32_t dy_u[4] = {0u, 0u, (uint32_t)-1, 1u};

    vuint32m1_t vdx = __riscv_vle32_v_u32m1(dx_u, vl4);
    vuint32m1_t vdy = __riscv_vle32_v_u32m1(dy_u, vl4);

    vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0u, vl4);
    vuint32m1_t vone_u32 = __riscv_vmv_v_x_u32m1(1u, vl4);
    vuint8mf4_t vone_u8 = __riscv_vmv_v_x_u8mf4((uint8_t)1, vl4);

    uint32_t cols_u = (uint32_t)cols;
    uint32_t rows_u = (uint32_t)rows;
    uint32_t target_u = (uint32_t)target;

    vact_acc = vzero_u32;
    vscore_acc = vzero_u32;

    for (int p = 0; p < center_count; p += step) {
        int x = centers[2 * p];
        int y = centers[2 * p + 1];

        vuint32m1_t vx = __riscv_vadd_vx_u32m1(vdx, (uint32_t)x, vl4);
        vuint32m1_t vy = __riscv_vadd_vx_u32m1(vdy, (uint32_t)y, vl4);

        vbool32_t mx = __riscv_vmsltu_vx_u32m1_b32(vx, rows_u, vl4);
        vbool32_t my = __riscv_vmsltu_vx_u32m1_b32(vy, cols_u, vl4);
        vbool32_t minb = __riscv_vmand_mm_b32(mx, my, vl4);

        vuint32m1_t vidx = __riscv_vadd_vv_u32m1(__riscv_vmul_vx_u32m1(vx, cols_u, vl4), vy, vl4);
        vuint32m1_t vidx_safe = __riscv_vmerge_vvm_u32m1(vzero_u32, vidx, minb, vl4);

        vuint32m1_t off_grid = __riscv_vsll_vx_u32m1(vidx_safe, 2, vl4);

        vuint32m1_t vcell = __riscv_vloxei32_v_u32m1((const uint32_t *)grid, off_grid, vl4);
        vuint8mf4_t vseen = __riscv_vloxei32_v_u8mf4((const uint8_t *)vis, vidx_safe, vl4);

        vbool32_t m_seen0 = __riscv_vmseq_vx_u8mf4_b32(vseen, 0, vl4);
        vbool32_t m_seenNZ = __riscv_vmsne_vx_u8mf4_b32(vseen, 0, vl4);

        vbool32_t m_cell_eq = __riscv_vmseq_vx_u32m1_b32(vcell, target_u, vl4);
        vbool32_t m_cell_ne = __riscv_vmsne_vx_u32m1_b32(vcell, target_u, vl4);

        vbool32_t cond_add = __riscv_vmand_mm_b32(minb, m_seen0, vl4);
        cond_add = __riscv_vmand_mm_b32(cond_add, m_cell_eq, vl4);

        vbool32_t cond_sub = __riscv_vmand_mm_b32(minb, m_seenNZ, vl4);
        cond_sub = __riscv_vmand_mm_b32(cond_sub, m_cell_ne, vl4);

        __riscv_vsoxei32_v_u8mf4_m(cond_add, (uint8_t *)vis, vidx_safe, vone_u8, vl4);

        vuint32m1_t vact_delta = __riscv_vmerge_vvm_u32m1(vzero_u32, vone_u32, cond_add, vl4);
        vact_acc = __riscv_vadd_vv_u32m1(vact_acc, vact_delta, vl4);

        vuint32m1_t vpar = __riscv_vand_vx_u32m1(__riscv_vadd_vv_u32m1(vx, vy, vl4), 1u, vl4);
        vuint32m1_t vadd = __riscv_vadd_vx_u32m1(vpar, target_u, vl4);
        vuint32m1_t vadd_sel = __riscv_vmerge_vvm_u32m1(vzero_u32, vadd, cond_add, vl4);
        vscore_acc = __riscv_vadd_vv_u32m1(vscore_acc, vadd_sel, vl4);

        vuint32m1_t vsub = __riscv_vadd_vx_u32m1(__riscv_vand_vx_u32m1(vcell, 1u, vl4), 1u, vl4);
        vuint32m1_t vsub_sel = __riscv_vmerge_vvm_u32m1(vzero_u32, vsub, cond_sub, vl4);
        vscore_acc = __riscv_vsub_vv_u32m1(vscore_acc, vsub_sel, vl4);
    }

    vuint32m1_t init = __riscv_vmv_v_x_u32m1(0u, 1);
    vuint32m1_t vact_sum = __riscv_vredsum_vs_u32m1_u32m1(vact_acc, init, vl4);
    vuint32m1_t vscore_sum = __riscv_vredsum_vs_u32m1_u32m1(vscore_acc, init, vl4);

    uint32_t activated_u = 0;
    uint32_t score_u = 0;
    __riscv_vse32_v_u32m1(&activated_u, vact_sum, 1);
    __riscv_vse32_v_u32m1(&score_u, vscore_sum, 1);

    int activated = (int)activated_u;
    int score = (int)score_u;

    if (score_out) {
        *score_out = score;
    }
    return activated;
}
