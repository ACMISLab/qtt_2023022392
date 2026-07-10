/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7199
 * Dataset record id: teacher::codenet_e92c350a3b58946e_simple_seed::whitelist_strict_v1
 * sample_id: codenet_e92c350a3b58946e_simple_seed
 * split: val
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
int solve(int rows, int cols, char f[rows][cols]) {
    int x = -1;
    int y = -1;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            if (f[i][j] == '@') {
                x = i;
                y = j;
                f[i][j] = '.';
            }
        }
    }
    if (x < 0) {
        return -1;
    }
    return x * cols + y;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int rows, int cols, char f[rows][cols]) {
    int x = -1;
    int y = -1;
    if (rows <= 0 || cols <= 0) return -1;

    for (int i = 0; i < rows; ++i) {
        uint8_t *row = (uint8_t *)f[i];
        int row_y = -1;

        for (int j = cols; j > 0; ) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)j);
            uint8_t *base = row + (j - 1);
            const ptrdiff_t stride = (ptrdiff_t)-1;

            vuint8m1_t v = __riscv_vlse8_v_u8m1((const uint8_t *)base, stride, vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'@', vl);
            vuint8m1_t vout = __riscv_vmerge_vxm_u8m1(v, (uint8_t)'.', m, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)base, stride, vout, vl);

            if (row_y < 0) {
                long idx = __riscv_vfirst_m_b8(m, vl);
                if (idx >= 0) {
                    row_y = (j - 1) - (int)idx;
                }
            }

            j -= (int)vl;
        }

        if (row_y >= 0) {
            x = i;
            y = row_y;
        }
    }

    return (x < 0) ? -1 : (x * cols + y);
}
