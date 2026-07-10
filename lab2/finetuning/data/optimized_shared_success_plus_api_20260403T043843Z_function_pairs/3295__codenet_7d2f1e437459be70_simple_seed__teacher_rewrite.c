/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3295
 * Dataset record id: teacher::codenet_7d2f1e437459be70_simple_seed::grounded_direct_v1
 * sample_id: codenet_7d2f1e437459be70_simple_seed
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
void toggle_flagged_rows(int *vvi, const int *flag, int rows, int cols) {
    for (int i = 0; i < rows; ++i) {
        if (flag[i] == 1) {
            for (int j = 0; j < cols; ++j) {
                int idx = i * cols + j;
                if (vvi[idx] == 1) vvi[idx] = 0;
                else if (vvi[idx] == 0) vvi[idx] = 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void toggle_flagged_rows(int *vvi, const int *flag, int rows, int cols) {
    for (int i = 0; i < rows; ++i) {
        if (flag[i] == 1) {
            int base = i * cols;
            int j = 0;
            while (j < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                vint32m1_t x = __riscv_vle32_v_i32m1((const int32_t *)(vvi + base + j), vl);
                vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(x, 0, vl);
                vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(x, 1, vl);
                x = __riscv_vmerge_vxm_i32m1(x, 1, m0, vl);
                x = __riscv_vmerge_vxm_i32m1(x, 0, m1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(vvi + base + j), x, vl);
                j += (int)vl;
            }
        }
    }
}
