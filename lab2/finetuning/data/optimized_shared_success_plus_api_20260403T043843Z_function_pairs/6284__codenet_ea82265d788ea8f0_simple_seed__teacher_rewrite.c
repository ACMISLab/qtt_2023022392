/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6284
 * Dataset record id: teacher::codenet_ea82265d788ea8f0_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ea82265d788ea8f0_simple_seed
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
int toggle_masked_rows(int n, int C, int in[10][C], int max_O) {
    for (int idx = 0; idx < 10 * C; ++idx) {
        int r = idx / C;
        int c = idx - r * C;
        if ((n >> r) & 1) {
            in[r][c] = !in[r][c];
        }
    }
    return max_O;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toggle_masked_rows(int n, int C, int in[10][C], int max_O)
{
    for (int r = 0; r < 10; ++r) {
        if (((n >> r) & 1) == 0) continue;

        int *row = in[r];
        int c = 0;
        while (c < C) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(C - c));
            vint32m1_t x = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
            vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(x, 0, vl);
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t y = __riscv_vmerge_vvm_i32m1(v0, v1, m0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + c), y, vl);
            c += (int)vl;
        }
    }
    return max_O;
}
