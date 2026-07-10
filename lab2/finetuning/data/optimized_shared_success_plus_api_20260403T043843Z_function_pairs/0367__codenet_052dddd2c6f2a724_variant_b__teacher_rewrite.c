/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0367
 * Dataset record id: teacher::codenet_052dddd2c6f2a724_variant_b::grounded_direct_v1
 * sample_id: codenet_052dddd2c6f2a724_variant_b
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
int block_neighborhood_transform(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int br = 0;
    int checksum = 0;

    while (br < rows) {
        int bc = 0;

        while (bc < cols) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            int block_sum = 0;
            int r = br;

            while (r < r_end) {
                int c = bc;

                while (c < c_end) {
                    int nsum = src[r * stride + c];

                    if (r > 0) nsum += src[(r - 1) * stride + c];
                    if (r + 1 < rows) nsum += src[(r + 1) * stride + c];
                    if (c > 0) nsum += src[r * stride + (c - 1)];
                    if (c + 1 < cols) nsum += src[r * stride + (c + 1)];

                    dst[r * stride + c] = nsum;
                    block_sum += nsum;
                    c++;
                }

                r++;
            }

            checksum ^= (block_sum + br * 131 + bc * 17);
            bc += block_w;
        }

        br += block_h;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_transform(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int br = 0;
    int checksum = 0;
    int use_vector = (src != dst);

    while (br < rows) {
        int bc = 0;

        while (bc < cols) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            int block_sum = 0;
            int r = br;

            while (r < r_end) {
                int row_off = r * stride;
                int c = bc;

                int vec_start = bc;
                int vec_end = c_end;
                if (vec_start < 1) vec_start = 1;
                if (vec_end > cols - 1) vec_end = cols - 1;

                while (c < c_end && c < vec_start) {
                    int nsum = src[row_off + c];
                    if (r > 0) nsum += src[(r - 1) * stride + c];
                    if (r + 1 < rows) nsum += src[(r + 1) * stride + c];
                    if (c > 0) nsum += src[row_off + (c - 1)];
                    if (c + 1 < cols) nsum += src[row_off + (c + 1)];
                    dst[row_off + c] = nsum;
                    block_sum += nsum;
                    c++;
                }

                if (use_vector && c < vec_end) {
                    const int *row_ptr = src + row_off;
                    int64_t partial[1];

                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
                        vint32m1_t vsum = __riscv_vle32_v_i32m1(row_ptr + c, vl);

                        if (r > 0) {
                            vint32m1_t vup = __riscv_vle32_v_i32m1(row_ptr + c - stride, vl);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                        }
                        if (r + 1 < rows) {
                            vint32m1_t vdown = __riscv_vle32_v_i32m1(row_ptr + c + stride, vl);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                        }

                        vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                        __riscv_vse32_v_i32m1(dst + row_off + c, vsum, vl);

                        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, 1);
                        vacc = __riscv_vwredsum_vs_i32m1_i64m1(vsum, vacc, vl);
                        __riscv_vse64_v_i64m1(partial, vacc, 1);
                        block_sum += (int)partial[0];

                        c += (int)vl;
                    }
                }

                while (c < c_end) {
                    int nsum = src[row_off + c];
                    if (r > 0) nsum += src[(r - 1) * stride + c];
                    if (r + 1 < rows) nsum += src[(r + 1) * stride + c];
                    if (c > 0) nsum += src[row_off + (c - 1)];
                    if (c + 1 < cols) nsum += src[row_off + (c + 1)];
                    dst[row_off + c] = nsum;
                    block_sum += nsum;
                    c++;
                }

                r++;
            }

            checksum ^= (block_sum + br * 131 + bc * 17);
            bc += block_w;
        }

        br += block_h;
    }

    return checksum;
}
