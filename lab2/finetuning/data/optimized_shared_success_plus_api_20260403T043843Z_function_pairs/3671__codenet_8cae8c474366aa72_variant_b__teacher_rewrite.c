/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3671
 * Dataset record id: teacher::codenet_8cae8c474366aa72_variant_b::grounded_direct_v1
 * sample_id: codenet_8cae8c474366aa72_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void accumulate_neighbors_blocked(const int *src, int *dst, int rows, int cols, int block_size) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (block_size <= 0) {
        block_size = 16;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            dst[base + c] = src[base + c];
        }
    }

    for (int br = 1; br < rows - 1; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                int row = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = row + c;
                    int sum = 0;
                    sum += src[idx - cols - 1];
                    sum += src[idx - cols];
                    sum += src[idx - cols + 1];
                    sum += src[idx - 1];
                    sum += src[idx];
                    sum += src[idx + 1];
                    sum += src[idx + cols - 1];
                    sum += src[idx + cols];
                    sum += src[idx + cols + 1];
                    dst[idx] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_neighbors_blocked(const int *src, int *dst, int rows, int cols, int block_size)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (block_size <= 0) {
        block_size = 16;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        const int *src_row = src + base;
        int *dst_row = dst + base;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(src_row + c, vl);
            __riscv_vse32_v_i32m1(dst_row + c, v, vl);
            c += (int)vl;
        }
    }

    for (int br = 1; br < rows - 1; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                int row = r * cols;
                const int *src_row = src + row;
                int *dst_row = dst + row;
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    const int *p = src_row + c;

                    vint32m1_t top_l = __riscv_vle32_v_i32m1(p - cols - 1, vl);
                    vint32m1_t top_c = __riscv_vle32_v_i32m1(p - cols, vl);
                    vint32m1_t top_r = __riscv_vle32_v_i32m1(p - cols + 1, vl);

                    vint32m1_t mid_l = __riscv_vle32_v_i32m1(p - 1, vl);
                    vint32m1_t mid_c = __riscv_vle32_v_i32m1(p, vl);
                    vint32m1_t mid_r = __riscv_vle32_v_i32m1(p + 1, vl);

                    vint32m1_t bot_l = __riscv_vle32_v_i32m1(p + cols - 1, vl);
                    vint32m1_t bot_c = __riscv_vle32_v_i32m1(p + cols, vl);
                    vint32m1_t bot_r = __riscv_vle32_v_i32m1(p + cols + 1, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(top_l, top_c, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, top_r, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, mid_l, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, mid_c, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, mid_r, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, bot_l, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, bot_c, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, bot_r, vl);

                    __riscv_vse32_v_i32m1(dst_row + c, sum, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
