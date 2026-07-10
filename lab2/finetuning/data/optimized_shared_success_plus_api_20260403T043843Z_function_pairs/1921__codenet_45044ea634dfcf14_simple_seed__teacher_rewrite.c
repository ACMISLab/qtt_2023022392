/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1921
 * Dataset record id: teacher::codenet_45044ea634dfcf14_simple_seed::grounded_direct_v1
 * sample_id: codenet_45044ea634dfcf14_simple_seed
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
void collapse_grid_columns(int H, int grid[restrict static H][5], const int score_grid[restrict static H][5]) {
    for (int j = 0; j < 5; ++j) {
        int top = H - 1;
        for (int i = H - 1; i >= 0; --i) {
            int v = grid[i][j];
            if (v != score_grid[i][j]) {
                grid[top][j] = v;
                --top;
            }
        }
        for (int i = top; i >= 0; --i) {
            grid[i][j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void collapse_grid_columns(int H, int grid[restrict static H][5], const int score_grid[restrict static H][5])
{
    if (H <= 0) {
        return;
    }

    const ptrdiff_t row_stride = (ptrdiff_t)5 * (ptrdiff_t)sizeof(int);

    for (int j = 0; j < 5; ++j) {
        int top = H - 1;
        int i = H - 1;

        while (i >= 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i + 1));

            const int32_t *gptr = (const int32_t *)&grid[i][j];
            const int32_t *sptr = (const int32_t *)&score_grid[i][j];

            vint32m1_t vg = __riscv_vlse32_v_i32m1(gptr, -row_stride, vl);
            vint32m1_t vs = __riscv_vlse32_v_i32m1(sptr, -row_stride, vl);

            vbool32_t m_keep = __riscv_vmsne_vv_i32m1_b32(vg, vs, vl);
            size_t k = __riscv_vcpop_m_b32(m_keep, vl);
            if (k != 0) {
                vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vg, m_keep, vl);
                __riscv_vsse32_v_i32m1((int32_t *)&grid[top][j], -row_stride, vpacked, k);
                top -= (int)k;
            }

            i -= (int)vl;
        }

        for (int z = top; z >= 0; --z) {
            grid[z][j] = 0;
        }
    }
}
