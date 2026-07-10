/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7047
 * Dataset record id: teacher::codenet_b825389a4ead6c3c_variant_b::grounded_direct_v1
 * sample_id: codenet_b825389a4ead6c3c_variant_b
 * split: val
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
int compute_block_digit_deltas(int rows, int cols, const int a[rows][cols], const int b[rows][cols], int out[rows][cols]) {
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int valid_blocks = 0;

    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int a00 = a[r][c];
            int a01 = a[r][c + 1];
            int a10 = a[r + 1][c];
            int a11 = a[r + 1][c + 1];

            int b00 = b[r][c];
            int b01 = b[r][c + 1];
            int b10 = b[r + 1][c];
            int b11 = b[r + 1][c + 1];

            int all_small =
                !(a00 > 9 || a00 < -9 || a01 > 9 || a01 < -9 ||
                  a10 > 9 || a10 < -9 || a11 > 9 || a11 < -9 ||
                  b00 > 9 || b00 < -9 || b01 > 9 || b01 < -9 ||
                  b10 > 9 || b10 < -9 || b11 > 9 || b11 < -9);

            if (all_small) {
                int sum_a = a00 + a01 + a10 + a11;
                int sum_b = b00 + b01 + b10 + b11;
                out[r][c] = sum_a - sum_b;
                ++valid_blocks;
            } else {
                out[r][c] = 0;
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        out[rows - 1][c] = 0;
    }
    for (int r = 0; r < rows - 1; ++r) {
        out[r][cols - 1] = 0;
    }

    return valid_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_digit_deltas(int rows, int cols, const int a[rows][cols], const int b[rows][cols],
                              int out[rows][cols])
{
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int valid_blocks = 0;
    const int inner_cols = cols - 1;

    for (int r = 0; r < rows - 1; ++r) {
        int c = 0;
        while (c < inner_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - c));

            vint32m1_t va00 = __riscv_vle32_v_i32m1((const int32_t *)&a[r][c], vl);
            vint32m1_t va01 = __riscv_vle32_v_i32m1((const int32_t *)&a[r][c + 1], vl);
            vint32m1_t va10 = __riscv_vle32_v_i32m1((const int32_t *)&a[r + 1][c], vl);
            vint32m1_t va11 = __riscv_vle32_v_i32m1((const int32_t *)&a[r + 1][c + 1], vl);

            vint32m1_t vb00 = __riscv_vle32_v_i32m1((const int32_t *)&b[r][c], vl);
            vint32m1_t vb01 = __riscv_vle32_v_i32m1((const int32_t *)&b[r][c + 1], vl);
            vint32m1_t vb10 = __riscv_vle32_v_i32m1((const int32_t *)&b[r + 1][c], vl);
            vint32m1_t vb11 = __riscv_vle32_v_i32m1((const int32_t *)&b[r + 1][c + 1], vl);

            vbool32_t out_of_range = __riscv_vmclr_m_b32(vl);

            vbool32_t m;

            m = __riscv_vmsgt_vx_i32m1_b32(va00, 9, vl);
            m = __riscv_vmor_mm_b32(m, __riscv_vmslt_vx_i32m1_b32(va00, -9, vl), vl);
            out_of_range = __riscv_vmor_mm_b32(out_of_range, m, vl);

            m = __riscv_vmsgt_vx_i32m1_b32(va01, 9, vl);
            m = __riscv_vmor_mm_b32(m, __riscv_vmslt_vx_i32m1_b32(va01, -9, vl), vl);
            out_of_range = __riscv_vmor_mm_b32(out_of_range, m, vl);

            m = __riscv_vmsgt_vx_i32m1_b32(va10, 9, vl);
            m = __riscv_vmor_mm_b32(m, __riscv_vmslt_vx_i32m1_b32(va10, -9, vl), vl);
            out_of_range = __riscv_vmor_mm_b32(out_of_range, m, vl);

            m = __riscv_vmsgt_vx_i32m1_b32(va11, 9, vl);
            m = __riscv_vmor_mm_b32(m, __riscv_vmslt_vx_i32m1_b32(va11, -9, vl), vl);
            out_of_range = __riscv_vmor_mm_b32(out_of_range, m, vl);

            m = __riscv_vmsgt_vx_i32m1_b32(vb00, 9, vl);
            m = __riscv_vmor_mm_b32(m, __riscv_vmslt_vx_i32m1_b32(vb00, -9, vl), vl);
            out_of_range = __riscv_vmor_mm_b32(out_of_range, m, vl);

            m = __riscv_vmsgt_vx_i32m1_b32(vb01, 9, vl);
            m = __riscv_vmor_mm_b32(m, __riscv_vmslt_vx_i32m1_b32(vb01, -9, vl), vl);
            out_of_range = __riscv_vmor_mm_b32(out_of_range, m, vl);

            m = __riscv_vmsgt_vx_i32m1_b32(vb10, 9, vl);
            m = __riscv_vmor_mm_b32(m, __riscv_vmslt_vx_i32m1_b32(vb10, -9, vl), vl);
            out_of_range = __riscv_vmor_mm_b32(out_of_range, m, vl);

            m = __riscv_vmsgt_vx_i32m1_b32(vb11, 9, vl);
            m = __riscv_vmor_mm_b32(m, __riscv_vmslt_vx_i32m1_b32(vb11, -9, vl), vl);
            out_of_range = __riscv_vmor_mm_b32(out_of_range, m, vl);

            vbool32_t all_small = __riscv_vmnot_m_b32(out_of_range, vl);

            vint32m1_t sum_a = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(va00, va01, vl),
                                                     __riscv_vadd_vv_i32m1(va10, va11, vl), vl);
            vint32m1_t sum_b = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vb00, vb01, vl),
                                                     __riscv_vadd_vv_i32m1(vb10, vb11, vl), vl);
            vint32m1_t diff = __riscv_vsub_vv_i32m1(sum_a, sum_b, vl);

            int32_t *outp = (int32_t *)&out[r][c];
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1_m(__riscv_vmnot_m_b32(all_small, vl), outp, vzero, vl);
            __riscv_vse32_v_i32m1_m(all_small, outp, diff, vl);

            valid_blocks += (int)__riscv_vcpop_m_b32(all_small, vl);

            c += (int)vl;
        }
    }

    for (int c = 0; c < cols; ++c) {
        out[rows - 1][c] = 0;
    }
    for (int r = 0; r < rows - 1; ++r) {
        out[r][cols - 1] = 0;
    }

    return valid_blocks;
}
