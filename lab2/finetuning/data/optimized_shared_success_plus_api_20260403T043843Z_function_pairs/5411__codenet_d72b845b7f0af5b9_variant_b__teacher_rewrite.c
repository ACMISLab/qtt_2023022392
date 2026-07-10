/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5411
 * Dataset record id: teacher::codenet_d72b845b7f0af5b9_variant_b::grounded_direct_v1
 * sample_id: codenet_d72b845b7f0af5b9_variant_b
 * split: train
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
void shifted_tile_neighborhood_accum(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    const int block = 4;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int shift = (r + bc + 1) % cols;

                for (int c = bc; c < c_end; ++c) {
                    int src_c = c - shift;
                    if (src_c < 0) {
                        src_c += cols;
                    }

                    int up = (r > 0) ? (r - 1) : r;
                    int down = (r + 1 < rows) ? (r + 1) : r;
                    int left = (src_c > 0) ? (src_c - 1) : (cols - 1);
                    int right = (src_c + 1 < cols) ? (src_c + 1) : 0;

                    dst[r * cols + c] =
                        src[r * cols + src_c] +
                        src[up * cols + src_c] +
                        src[down * cols + src_c] +
                        src[r * cols + left] +
                        src[r * cols + right];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shifted_tile_neighborhood_accum(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    const int block = 4;
    const int base_len = (cols < block) ? cols : block;

    for (int r = 0; r < rows; ++r) {
        const int up = (r > 0) ? (r - 1) : r;
        const int down = (r + 1 < rows) ? (r + 1) : r;

        const int *row_ptr = src + (ptrdiff_t)r * (ptrdiff_t)cols;
        const int *up_ptr = src + (ptrdiff_t)up * (ptrdiff_t)cols;
        const int *down_ptr = src + (ptrdiff_t)down * (ptrdiff_t)cols;
        int *dst_ptr = dst + (ptrdiff_t)r * (ptrdiff_t)cols;

        int t = (r + 1) % cols;
        int src_start = (t == 0) ? 0 : (cols - t);

        size_t vl_base = __riscv_vsetvl_e32m1((size_t)base_len);
        vint32m1_t v_sum;

        if (src_start > 0 && src_start + base_len < cols) {
            vint32m1_t v_center = __riscv_vle32_v_i32m1(row_ptr + src_start, vl_base);
            vint32m1_t v_up = __riscv_vle32_v_i32m1(up_ptr + src_start, vl_base);
            vint32m1_t v_down = __riscv_vle32_v_i32m1(down_ptr + src_start, vl_base);
            vint32m1_t v_left = __riscv_vle32_v_i32m1(row_ptr + src_start - 1, vl_base);
            vint32m1_t v_right = __riscv_vle32_v_i32m1(row_ptr + src_start + 1, vl_base);

            v_sum = __riscv_vadd_vv_i32m1(v_center, v_up, vl_base);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl_base);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl_base);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl_base);
        } else {
            int out[4];
            for (int o = 0; o < base_len; ++o) {
                int src_c = src_start + o;
                if (src_c >= cols) {
                    src_c -= cols;
                }
                int left = (src_c > 0) ? (src_c - 1) : (cols - 1);
                int right = (src_c + 1 < cols) ? (src_c + 1) : 0;
                out[o] = row_ptr[src_c] + up_ptr[src_c] + down_ptr[src_c] + row_ptr[left] + row_ptr[right];
            }
            v_sum = __riscv_vle32_v_i32m1(out, vl_base);
        }

        for (int bc = 0; bc < cols; bc += block) {
            int len = cols - bc;
            if (len > block) {
                len = block;
            }
            size_t vl = __riscv_vsetvl_e32m1((size_t)len);
            __riscv_vse32_v_i32m1(dst_ptr + bc, v_sum, vl);
        }
    }
}
