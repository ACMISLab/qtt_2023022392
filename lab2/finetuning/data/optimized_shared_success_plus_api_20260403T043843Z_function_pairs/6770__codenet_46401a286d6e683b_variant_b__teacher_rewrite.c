/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6770
 * Dataset record id: teacher::codenet_46401a286d6e683b_variant_b::grounded_direct_v1
 * sample_id: codenet_46401a286d6e683b_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int has_strong_neighborhood(const int *grid, int rows, int cols, int stride, int center_min, int neighborhood_min) {
    if (grid == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int center = grid[r * stride + c];
            if (center < center_min) {
                continue;
            }

            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = grid + (r + dr) * stride + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    sum += row_ptr[dc];
                }
            }

            if (sum >= neighborhood_min) {
                return 1;
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_strong_neighborhood(const int *grid, int rows, int cols, int stride, int center_min, int neighborhood_min)
{
    if (grid == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *top = grid + (ptrdiff_t)(r - 1) * stride + (c - 1);
            const int *mid = grid + (ptrdiff_t)r * stride + (c - 1);
            const int *bot = grid + (ptrdiff_t)(r + 1) * stride + (c - 1);

            vint32m1_t t0 = __riscv_vle32_v_i32m1((const int32_t *)(top + 0), vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1((const int32_t *)(top + 1), vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1((const int32_t *)(top + 2), vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(mid + 0), vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(mid + 1), vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(mid + 2), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(bot + 0), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(bot + 1), vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(bot + 2), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

            vbool32_t mc = __riscv_vmsge_vx_i32m1_b32(m1, center_min, vl);
            vbool32_t ms = __riscv_vmsge_vx_i32m1_b32(sum, neighborhood_min, vl);
            vbool32_t mhit = __riscv_vmand_mm_b32(mc, ms, vl);
            if (__riscv_vfirst_m_b32(mhit, vl) >= 0) {
                return 1;
            }

            c += (int)vl;
        }
    }

    return 0;
}
