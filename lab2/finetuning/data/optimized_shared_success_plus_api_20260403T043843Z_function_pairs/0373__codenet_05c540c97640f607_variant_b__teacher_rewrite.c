/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0373
 * Dataset record id: teacher::codenet_05c540c97640f607_variant_b::grounded_direct_v1
 * sample_id: codenet_05c540c97640f607_variant_b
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
int threshold_neighborhood_sum_mask(int rows, int cols, const int grid[rows][cols], int radius, int threshold, unsigned char mask[rows][cols]) {
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int prefix[rows + 1][cols + 1];
    for (int i = 0; i <= rows; ++i) {
        prefix[i][0] = 0;
    }
    for (int j = 0; j <= cols; ++j) {
        prefix[0][j] = 0;
    }

    for (int i = 1; i <= rows; ++i) {
        for (int j = 1; j <= cols; ++j) {
            prefix[i][j] = grid[i - 1][j - 1]
                         + prefix[i - 1][j]
                         + prefix[i][j - 1]
                         - prefix[i - 1][j - 1];
        }
    }

    int marked = 0;
    for (int i = 0; i < rows; ++i) {
        int top = i - radius;
        int bottom = i + radius;
        if (top < 0) top = 0;
        if (bottom >= rows) bottom = rows - 1;

        for (int j = 0; j < cols; ++j) {
            int left = j - radius;
            int right = j + radius;
            if (left < 0) left = 0;
            if (right >= cols) right = cols - 1;

            int r1 = top;
            int c1 = left;
            int r2 = bottom + 1;
            int c2 = right + 1;

            int sum = prefix[r2][c2] - prefix[r1][c2] - prefix[r2][c1] + prefix[r1][c1];
            unsigned char v = (sum >= threshold) ? 1u : 0u;
            mask[i][j] = v;
            marked += v;
        }
    }

    return marked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int threshold_neighborhood_sum_mask(int rows, int cols, const int grid[rows][cols], int radius, int threshold, unsigned char mask[rows][cols])
{
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int prefix[rows + 1][cols + 1];

    {
        int *row0 = &prefix[0][0];
        int remaining = cols + 1;
        int offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row0 + offset, vz, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    }

    for (int i = 1; i <= rows; ++i) {
        prefix[i][0] = 0;
    }

    for (int i = 1; i <= rows; ++i) {
        for (int j = 1; j <= cols; ++j) {
            prefix[i][j] = grid[i - 1][j - 1]
                         + prefix[i - 1][j]
                         + prefix[i][j - 1]
                         - prefix[i - 1][j - 1];
        }
    }

    int marked = 0;
    size_t vlmax_count = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vmarked_acc = __riscv_vmv_v_x_u32m1(0u, vlmax_count);

    for (int i = 0; i < rows; ++i) {
        int top = i - radius;
        int bottom = i + radius;
        if (top < 0) top = 0;
        if (bottom >= rows) bottom = rows - 1;

        int r1 = top;
        int r2 = bottom + 1;
        const int *row_r1 = prefix[r1];
        const int *row_r2 = prefix[r2];

        int left_end = radius;
        if (left_end > cols) left_end = cols;

        for (int j = 0; j < left_end; ++j) {
            int left = j - radius;
            int right = j + radius;
            if (left < 0) left = 0;
            if (right >= cols) right = cols - 1;

            int c1 = left;
            int c2 = right + 1;
            int sum = row_r2[c2] - row_r1[c2] - row_r2[c1] + row_r1[c1];
            unsigned char v = (sum >= threshold) ? 1u : 0u;
            mask[i][j] = v;
            marked += (int)v;
        }

        int vec_start = radius;
        if (vec_start < 0) vec_start = 0;
        if (vec_start > cols) vec_start = cols;

        int vec_end = cols - radius;
        if (vec_end < vec_start) vec_end = vec_start;

        int j = vec_start;
        while (j < vec_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - j));
            int c2_base = j + radius + 1;
            int c1_base = j - radius;

            vint32m1_t v_r2_c2 = __riscv_vle32_v_i32m1(row_r2 + c2_base, vl);
            vint32m1_t v_r1_c2 = __riscv_vle32_v_i32m1(row_r1 + c2_base, vl);
            vint32m1_t v_r2_c1 = __riscv_vle32_v_i32m1(row_r2 + c1_base, vl);
            vint32m1_t v_r1_c1 = __riscv_vle32_v_i32m1(row_r1 + c1_base, vl);

            vint32m1_t v_sum = __riscv_vsub_vv_i32m1(v_r2_c2, v_r1_c2, vl);
            v_sum = __riscv_vsub_vv_i32m1(v_sum, v_r2_c1, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_r1_c1, vl);

            vbool32_t m = __riscv_vmsge_vx_i32m1_b32(v_sum, threshold, vl);
            vuint8mf4_t v0_8 = __riscv_vmv_v_x_u8mf4(0u, vl);
            vuint8mf4_t v1_8 = __riscv_vmv_v_x_u8mf4(1u, vl);
            vuint8mf4_t vmask8 = __riscv_vmerge_vvm_u8mf4(v0_8, v1_8, m, vl);
            __riscv_vse8_v_u8mf4(&mask[i][j], vmask8, vl);

            vuint32m1_t v0_32 = __riscv_vmv_v_x_u32m1(0u, vl);
            vuint32m1_t v1_32 = __riscv_vmv_v_x_u32m1(1u, vl);
            vuint32m1_t vmark = __riscv_vmerge_vvm_u32m1(v0_32, v1_32, m, vl);
            vmarked_acc = __riscv_vadd_vv_u32m1(vmarked_acc, vmark, vl);

            j += (int)vl;
        }

        int right_start = cols - radius;
        if (right_start < left_end) right_start = left_end;
        if (right_start < vec_end) right_start = vec_end;

        for (int j2 = right_start; j2 < cols; ++j2) {
            int left = j2 - radius;
            int right = j2 + radius;
            if (left < 0) left = 0;
            if (right >= cols) right = cols - 1;

            int c1 = left;
            int c2 = right + 1;
            int sum = row_r2[c2] - row_r1[c2] - row_r2[c1] + row_r1[c1];
            unsigned char v = (sum >= threshold) ? 1u : 0u;
            mask[i][j2] = v;
            marked += (int)v;
        }
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax_count);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vmarked_acc, vzero, vlmax_count);
    uint32_t marked_vec;
    __riscv_vse32_v_u32m1(&marked_vec, vred, 1);
    marked += (int)marked_vec;

    return marked;
}
