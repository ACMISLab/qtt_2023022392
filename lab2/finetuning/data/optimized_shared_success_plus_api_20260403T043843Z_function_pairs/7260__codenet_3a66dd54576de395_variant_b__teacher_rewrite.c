/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7260
 * Dataset record id: teacher::codenet_3a66dd54576de395_variant_b::grounded_direct_v1
 * sample_id: codenet_3a66dd54576de395_variant_b
 * split: test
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
void build_row_sieve_heatmap(unsigned char *grid_flags, int rows, int cols, int *row_prefix, int *heatmap) {
    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        if (cols > 0) {
            grid_flags[base] = 0;
            row_prefix[base] = 0;
        }
        if (cols > 1) {
            grid_flags[base + 1] = 0;
            row_prefix[base + 1] = 0;
        }

        for (int i = 2; i < cols; ++i) {
            if (grid_flags[base + i]) {
                for (int j = 2; i * j < cols; ++j) {
                    grid_flags[base + i * j] = 0;
                }
            }
            row_prefix[base + i] = row_prefix[base + i - 1] + (grid_flags[base + i] ? 1 : 0);
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int row_base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += row_prefix[row_base + cc];
                }
            }
            heatmap[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_row_sieve_heatmap(unsigned char *grid_flags, int rows, int cols, int *row_prefix, int *heatmap)
{
    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        if (cols > 0) {
            grid_flags[base] = 0;
            row_prefix[base] = 0;
        }
        if (cols > 1) {
            grid_flags[base + 1] = 0;
            row_prefix[base + 1] = 0;
        }

        for (int i = 2; i < cols; ++i) {
            if (grid_flags[base + i]) {
                for (int j = 2; i * j < cols; ++j) {
                    grid_flags[base + i * j] = 0;
                }
            }
            row_prefix[base + i] = row_prefix[base + i - 1] + (grid_flags[base + i] ? 1 : 0);
        }
    }

    if (rows <= 0 || cols <= 0) return;

    int32_t *rp32 = (int32_t *)row_prefix;
    int32_t *hm32 = (int32_t *)heatmap;

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        if (cols == 1) {
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) sum += rp32[rr * cols];
            hm32[r * cols] = sum;
            continue;
        }

        if (cols == 2) {
            for (int c = 0; c < 2; ++c) {
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                int sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    int row_base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) sum += rp32[row_base + cc];
                }
                hm32[r * cols + c] = sum;
            }
            continue;
        }

        {
            int c = 0;
            int c0 = 0;
            int c1 = 1;
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int row_base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) sum += rp32[row_base + cc];
            }
            hm32[r * cols + c] = sum;
        }

        int c = 1;
        int end = cols - 1;
        int32_t *out = hm32 + r * cols;
        int rr_count = r1 - r0 + 1;
        int32_t *rowp0 = rp32 + r0 * cols;
        int32_t *rowp1 = (rr_count >= 2) ? (rp32 + (r0 + 1) * cols) : rowp0;
        int32_t *rowp2 = (rr_count == 3) ? (rp32 + (r0 + 2) * cols) : rowp1;
        while (c < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));
            vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

            {
                vint32m1_t vL = __riscv_vle32_v_i32m1((const int32_t *)(rowp0 + (c - 1)), vl);
                vint32m1_t vM = __riscv_vle32_v_i32m1((const int32_t *)(rowp0 + c), vl);
                vint32m1_t vR = __riscv_vle32_v_i32m1((const int32_t *)(rowp0 + (c + 1)), vl);
                vint32m1_t h = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vL, vM, vl), vR, vl);
                acc = __riscv_vadd_vv_i32m1(acc, h, vl);
            }
            if (rr_count >= 2) {
                vint32m1_t vL = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + (c - 1)), vl);
                vint32m1_t vM = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + c), vl);
                vint32m1_t vR = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + (c + 1)), vl);
                vint32m1_t h = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vL, vM, vl), vR, vl);
                acc = __riscv_vadd_vv_i32m1(acc, h, vl);
            }
            if (rr_count == 3) {
                vint32m1_t vL = __riscv_vle32_v_i32m1((const int32_t *)(rowp2 + (c - 1)), vl);
                vint32m1_t vM = __riscv_vle32_v_i32m1((const int32_t *)(rowp2 + c), vl);
                vint32m1_t vR = __riscv_vle32_v_i32m1((const int32_t *)(rowp2 + (c + 1)), vl);
                vint32m1_t h = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vL, vM, vl), vR, vl);
                acc = __riscv_vadd_vv_i32m1(acc, h, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(out + c), acc, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int c0 = cols - 2;
            int c1 = cols - 1;
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int row_base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) sum += rp32[row_base + cc];
            }
            hm32[r * cols + c_last] = sum;
        }
    }
}
