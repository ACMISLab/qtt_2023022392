/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4111
 * Dataset record id: teacher::codenet_9dc374c29cd2a0b3_variant_b::grounded_direct_v1
 * sample_id: codenet_9dc374c29cd2a0b3_variant_b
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
int count_dense_active_cells(const int *grid, int rows, int cols, int min_neighbors) {
    if (!grid || rows < 3 || cols < 3) {
        return 0;
    }

    int total = 0;
    int r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int neighbors = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                const int *p = grid + rr * cols + (c - 1);
                int k = 0;
                while (k < 3) {
                    if (!(rr == r && k == 1) && p[k] != 0) {
                        neighbors++;
                    }
                    k++;
                }
                rr++;
            }

            if (grid[r * cols + c] != 0 && neighbors >= min_neighbors) {
                total++;
            }
            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_dense_active_cells(const int *grid, int rows, int cols, int min_neighbors)
{
    if (!grid || rows < 3 || cols < 3) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int32_t *top = (const int32_t *)(grid + (r - 1) * cols + c);
            const int32_t *mid = (const int32_t *)(grid + r * cols + c);
            const int32_t *bot = (const int32_t *)(grid + (r + 1) * cols + c);

            vint32m1_t v_tl = __riscv_vle32_v_i32m1(top - 1, vl);
            vint32m1_t v_tc = __riscv_vle32_v_i32m1(top, vl);
            vint32m1_t v_tr = __riscv_vle32_v_i32m1(top + 1, vl);
            vint32m1_t v_ml = __riscv_vle32_v_i32m1(mid - 1, vl);
            vint32m1_t v_mc = __riscv_vle32_v_i32m1(mid, vl);
            vint32m1_t v_mr = __riscv_vle32_v_i32m1(mid + 1, vl);
            vint32m1_t v_bl = __riscv_vle32_v_i32m1(bot - 1, vl);
            vint32m1_t v_bc = __riscv_vle32_v_i32m1(bot, vl);
            vint32m1_t v_br = __riscv_vle32_v_i32m1(bot + 1, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsne_vx_i32m1_b32(v_tl, 0, vl), vl), vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsne_vx_i32m1_b32(v_tc, 0, vl), vl), vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsne_vx_i32m1_b32(v_tr, 0, vl), vl), vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsne_vx_i32m1_b32(v_ml, 0, vl), vl), vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsne_vx_i32m1_b32(v_mr, 0, vl), vl), vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsne_vx_i32m1_b32(v_bl, 0, vl), vl), vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsne_vx_i32m1_b32(v_bc, 0, vl), vl), vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsne_vx_i32m1_b32(v_br, 0, vl), vl), vl);

            vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(v_mc, 0, vl);
            vbool32_t m_dense = __riscv_vmsge_vx_i32m1_b32(vcnt, min_neighbors, vl);
            vbool32_t m_ok = __riscv_vmand_mm_b32(m_active, m_dense, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vmerge_vxm_i32m1(vzero, 1, m_ok, vl), vl);

            c += (int)vl;
        }
    }

    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero2, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
