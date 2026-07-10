/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4024
 * Dataset record id: teacher::codenet_9b05a45df6ab1e88_variant_b::grounded_direct_v1
 * sample_id: codenet_9b05a45df6ab1e88_variant_b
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
int check_block_sums_sorted(const int *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 0 || cols < 0 || stride < cols) {
        return 0;
    }
    if (rows < 2 || cols < 2) {
        return 1;
    }

    for (int r = 0; r < rows - 1; ++r) {
        long long prev = (long long)matrix[r * stride] + matrix[r * stride + 1]
                       + matrix[(r + 1) * stride] + matrix[(r + 1) * stride + 1];

        for (int c = 1; c < cols - 1; ++c) {
            long long cur = (long long)matrix[r * stride + c] + matrix[r * stride + c + 1]
                          + matrix[(r + 1) * stride + c] + matrix[(r + 1) * stride + c + 1];

            if (cur < prev) {
                return 0;
            }
            prev = cur;
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_block_sums_sorted(const int *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 0 || cols < 0 || stride < cols) {
        return 0;
    }
    if (rows < 2 || cols < 2) {
        return 1;
    }

    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = matrix + r * stride;
        const int *row1 = matrix + (r + 1) * stride;

        long long prev = (long long)row0[0] + row0[1] + row1[0] + row1[1];

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)((cols - 1) - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);

            vint64m2_t s01 = __riscv_vwadd_vv_i64m2(v00, v01, vl);
            vint64m2_t s23 = __riscv_vwadd_vv_i64m2(v10, v11, vl);
            vint64m2_t cur = __riscv_vadd_vv_i64m2(s01, s23, vl);

            vint64m2_t prevv = __riscv_vslide1up_vx_i64m2(cur, prev, vl);
            vbool32_t bad = __riscv_vmslt_vv_i64m2_b32(cur, prevv, vl);
            if (__riscv_vcpop_m_b32(bad, vl) != 0) {
                return 0;
            }

            vint64m2_t lastv = __riscv_vslidedown_vx_i64m2(cur, vl - 1, vl);
            prev = __riscv_vmv_x_s_i64m2_i64(lastv);

            c += (int)vl;
        }
    }

    return 1;
}
