/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3077
 * Dataset record id: teacher::codenet_736f0e95b3dd180d_variant_b::grounded_direct_v1
 * sample_id: codenet_736f0e95b3dd180d_variant_b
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
int count_matching_2x2_blocks(const int *matrix, int rows, int cols, int target) {
    int count = 0;
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = 0; dr < 2; ++dr) {
                int base = (r + dr) * cols + c;
                for (int dc = 0; dc < 2; ++dc) {
                    sum += matrix[base + dc];
                }
            }
            if (sum == target) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_matching_2x2_blocks(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    const int limit = cols - 1;
    const int vlmax_i = (int)__riscv_vsetvl_e32m1((size_t)limit);
    const size_t vlmax = (size_t)vlmax_i;

    int count = 0;
    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = matrix + r * cols;
        const int *row1 = matrix + (r + 1) * cols;
        vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0u, vlmax);

        int c = 0;
        for (; c + vlmax_i <= limit; c += vlmax_i) {
            const size_t vl = vlmax;
            const vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            const vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            const vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            const vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);

            const vint32m1_t top = __riscv_vadd_vv_i32m1(v00, v01, vl);
            const vint32m1_t bot = __riscv_vadd_vv_i32m1(v10, v11, vl);
            const vint32m1_t sum = __riscv_vadd_vv_i32m1(top, bot, vl);

            const vbool32_t m = __riscv_vmseq_vx_i32m1_b32(sum, target, vl);
            vcnt = __riscv_vadd_vx_u32m1_m(m, vcnt, 1u, vl);
        }

        for (; c < limit; ++c) {
            int sum = row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
            if (sum == target) {
                count += 1;
            }
        }

        const vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vcnt, __riscv_vmv_v_x_u32m1(0u, vlmax), vlmax);
        count += (int)__riscv_vmv_x_s_u32m1_u32(vred);
    }

    return count;
}
