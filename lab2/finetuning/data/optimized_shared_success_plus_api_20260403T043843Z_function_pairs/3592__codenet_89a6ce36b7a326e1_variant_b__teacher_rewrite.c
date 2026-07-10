/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3592
 * Dataset record id: teacher::codenet_89a6ce36b7a326e1_variant_b::grounded_direct_v1
 * sample_id: codenet_89a6ce36b7a326e1_variant_b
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
int count_equal_2x2_neighborhoods(const int *grid, int rows, int cols, int target_sum) {
    if (grid == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;
    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = grid + r * cols;
        const int *row1 = row0 + cols;
        for (int c = 0; c < cols - 1; ++c) {
            int sum = row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
            if (sum == target_sum) {
                count++;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_equal_2x2_neighborhoods(const int *grid, int rows, int cols, int target_sum)
{
    if (grid == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;

    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = grid + r * cols;
        const int *row1 = row0 + cols;
        int c = 0;
        int remaining = cols - 1;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t a = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t b = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            vint32m1_t d = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t e = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);

            vint32m1_t s = __riscv_vadd_vv_i32m1(a, b, vl);
            s = __riscv_vadd_vv_i32m1(s, d, vl);
            s = __riscv_vadd_vv_i32m1(s, e, vl);

            vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(s, target_sum, vl);
            count += (int)__riscv_vcpop_m_b32(eq, vl);

            c += (int)vl;
            remaining -= (int)vl;
        }
    }

    return count;
}
