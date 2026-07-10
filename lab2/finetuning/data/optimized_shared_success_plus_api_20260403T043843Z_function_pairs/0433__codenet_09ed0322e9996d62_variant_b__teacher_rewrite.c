/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0433
 * Dataset record id: teacher::codenet_09ed0322e9996d62_variant_b::grounded_direct_v1
 * sample_id: codenet_09ed0322e9996d62_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int min_3x3_block_sum(const int *matrix, int rows, int cols, int stride) {
    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    long long best_sum = 0;
    int has_value = 0;

    for (int r = 0; r <= rows - 3; ++r) {
        for (int c = 0; c <= cols - 3; ++c) {
            long long sum = 0;

            for (int br = 0; br < 3; ++br) {
                const int *p = matrix + (r + br) * stride + c;
                for (int bc = 0; bc < 3; ++bc) {
                    sum += p[bc];
                }
            }

            if (!has_value || sum < best_sum) {
                best_sum = sum;
                has_value = 1;
            }
        }
    }

    return (int)best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_3x3_block_sum(const int *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    long long best_sum = 0;
    int has_value = 0;

    int out_cols = cols - 2;

    for (int r = 0; r <= rows - 3; ++r) {
        const int *row0 = matrix + (ptrdiff_t)r * (ptrdiff_t)stride;
        const int *row1 = row0 + stride;
        const int *row2 = row1 + stride;

        for (int c = 0; c < out_cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_cols - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row0 + c + 2, vl);

            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row1 + c + 2, vl);

            vint32m1_t v20 = __riscv_vle32_v_i32m1(row2 + c, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row2 + c + 1, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row2 + c + 2, vl);

            vint64m2_t vsum = __riscv_vsext_vf2_i64m2(v00, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v01, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v02, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v10, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v11, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v12, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v20, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v21, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v22, vl), vl);

            vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0x7fffffffffffffffLL, vl);
            vint64m1_t vmin = __riscv_vredmin_vs_i64m2_i64m1(vsum, vinit, vl);
            long long chunk_min = (long long)__riscv_vmv_x_s_i64m1_i64(vmin);

            if (!has_value || chunk_min < best_sum) {
                best_sum = chunk_min;
                has_value = 1;
            }

            c += (int)vl;
        }
    }

    return (int)best_sum;
}
