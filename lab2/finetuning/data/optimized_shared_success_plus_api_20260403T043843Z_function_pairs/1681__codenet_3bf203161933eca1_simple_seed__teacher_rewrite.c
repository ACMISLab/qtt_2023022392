/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1681
 * Dataset record id: teacher::codenet_3bf203161933eca1_simple_seed::grounded_direct_v1
 * sample_id: codenet_3bf203161933eca1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void bfs_relax_3x3_step(const int *restrict C, int *restrict D, int width, int cx, int cy) {
    int center_idx = cx * width + cy;
    int next_dist = D[center_idx] + 1;
    for (int k = 0; k < 9; ++k) {
        int nx = cx + (k / 3) - 1;
        int ny = cy + (k % 3) - 1;
        int nidx = nx * width + ny;
        int can_update = (C[nidx] == 1 && D[nidx] == -1);
        D[nidx] = can_update ? next_dist : D[nidx];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bfs_relax_3x3_step(const int *restrict C, int *restrict D, int width, int cx, int cy)
{
    int center_idx = cx * width + cy;
    int32_t next_dist = (int32_t)D[center_idx] + 1;

    size_t vl = __riscv_vsetvl_e32m1((size_t)3);
    if (vl != 3) {
        for (int k = 0; k < 9; ++k) {
            int nx = cx + (k / 3) - 1;
            int ny = cy + (k % 3) - 1;
            int nidx = nx * width + ny;
            int can_update = (C[nidx] == 1 && D[nidx] == -1);
            D[nidx] = can_update ? (int)next_dist : D[nidx];
        }
        return;
    }

    vint32m1_t vnext = __riscv_vmv_v_x_i32m1(next_dist, vl);

    for (int rx = -1; rx <= 1; ++rx) {
        int base = (cx + rx) * width + (cy - 1);
        const int32_t *cptr = (const int32_t *)(C + base);
        int32_t *dptr = (int32_t *)(D + base);

        vint32m1_t vc = __riscv_vle32_v_i32m1(cptr, vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1(dptr, vl);

        vbool32_t m_c1 = __riscv_vmseq_vx_i32m1_b32(vc, 1, vl);
        vbool32_t m_dneg1 = __riscv_vmseq_vx_i32m1_b32(vd, -1, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_c1, m_dneg1, vl);

        __riscv_vse32_v_i32m1_m(m, dptr, vnext, vl);
    }
}
