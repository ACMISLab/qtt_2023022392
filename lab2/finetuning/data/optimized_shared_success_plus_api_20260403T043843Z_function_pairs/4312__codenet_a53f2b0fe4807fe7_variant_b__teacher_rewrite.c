/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4312
 * Dataset record id: teacher::codenet_a53f2b0fe4807fe7_variant_b::grounded_direct_v1
 * sample_id: codenet_a53f2b0fe4807fe7_variant_b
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
int count_neighborhood_target_hits(const int *grid, int rows, int cols, int target) {
    int hits = 0;
    if (grid == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            int sum = 0;
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    int idx = (i + di) * cols + (j + dj);
                    sum += grid[idx];
                }
            }
            if (sum == target) {
                ++hits;
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighborhood_target_hits(const int *grid, int rows, int cols, int target)
{
    int hits = 0;
    if (grid == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    const int32_t *g = (const int32_t *)grid;

    for (int i = 1; i < rows - 1; ++i) {
        const int32_t *row_above = g + (i - 1) * cols;
        const int32_t *row_mid = g + i * cols;
        const int32_t *row_below = g + (i + 1) * cols;

        for (int j = 1; j < cols - 1; ) {
            const size_t remaining = (size_t)((cols - 1) - j);
            const size_t vl = __riscv_vsetvl_e32m1(remaining);

            const vint32m1_t a0 = __riscv_vle32_v_i32m1(row_above + (j - 1), vl);
            const vint32m1_t a1 = __riscv_vle32_v_i32m1(row_above + j, vl);
            const vint32m1_t a2 = __riscv_vle32_v_i32m1(row_above + (j + 1), vl);

            const vint32m1_t b0 = __riscv_vle32_v_i32m1(row_mid + (j - 1), vl);
            const vint32m1_t b1 = __riscv_vle32_v_i32m1(row_mid + j, vl);
            const vint32m1_t b2 = __riscv_vle32_v_i32m1(row_mid + (j + 1), vl);

            const vint32m1_t c0 = __riscv_vle32_v_i32m1(row_below + (j - 1), vl);
            const vint32m1_t c1 = __riscv_vle32_v_i32m1(row_below + j, vl);
            const vint32m1_t c2 = __riscv_vle32_v_i32m1(row_below + (j + 1), vl);

            vint32m1_t s = __riscv_vadd_vv_i32m1(a0, a1, vl);
            s = __riscv_vadd_vv_i32m1(s, a2, vl);
            s = __riscv_vadd_vv_i32m1(s, b0, vl);
            s = __riscv_vadd_vv_i32m1(s, b1, vl);
            s = __riscv_vadd_vv_i32m1(s, b2, vl);
            s = __riscv_vadd_vv_i32m1(s, c0, vl);
            s = __riscv_vadd_vv_i32m1(s, c1, vl);
            s = __riscv_vadd_vv_i32m1(s, c2, vl);

            const vbool32_t m = __riscv_vmseq_vx_i32m1_b32(s, target, vl);
            hits += (int)__riscv_vcpop_m_b32(m, vl);

            j += (int)vl;
        }
    }

    return hits;
}
