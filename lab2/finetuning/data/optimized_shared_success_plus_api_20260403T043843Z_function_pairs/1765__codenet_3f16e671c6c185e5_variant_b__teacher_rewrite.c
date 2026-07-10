/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1765
 * Dataset record id: teacher::codenet_3f16e671c6c185e5_variant_b::grounded_direct_v1
 * sample_id: codenet_3f16e671c6c185e5_variant_b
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
int most_common_block_average(const int *matrix, int rows, int cols, int stride, int block_h, int block_w) {
    int bins[101];
    for (int i = 0; i <= 100; ++i) {
        bins[i] = 0;
    }

    if (!matrix || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    for (int br = 0; br < rows; br += block_h) {
        for (int bc = 0; bc < cols; bc += block_w) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            long sum = 0;
            int count = 0;

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = matrix + r * stride + bc;
                for (int c = bc; c < c_end; ++c) {
                    sum += row_ptr[c - bc];
                    ++count;
                }
            }

            int avg = (count > 0) ? (int)(sum / count) : 0;
            if (avg < 0) avg = 0;
            if (avg > 100) avg = 100;
            bins[avg] += 1;
        }
    }

    int mode = 0;
    int times = bins[0];
    for (int i = 1; i <= 100; ++i) {
        if (bins[i] > times) {
            times = bins[i];
            mode = i;
        }
    }

    return mode;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int most_common_block_average(const int *matrix, int rows, int cols, int stride, int block_h, int block_w)
{
    int bins[101];
    for (int i = 0; i <= 100; ++i) {
        bins[i] = 0;
    }

    if (!matrix || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    for (int br = 0; br < rows; br += block_h) {
        for (int bc = 0; bc < cols; bc += block_w) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            const int width = c_end - bc;
            long long sum = 0;
            int count = 0;

            if (width >= 4) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)width);
                const int step = (int)vl;
                vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

                for (int r = br; r < r_end; ++r) {
                    const int *row_ptr = matrix + (ptrdiff_t)r * (ptrdiff_t)stride + bc;
                    int off = 0;
                    for (; off + step <= width; off += step) {
                        vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + off, vl);
                        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
                        vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl);
                    }
                    for (; off < width; ++off) {
                        sum += (long long)row_ptr[off];
                    }
                    count += width;
                }

                vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vl);
                sum += __riscv_vmv_x_s_i64m1_i64(red);
            } else {
                for (int r = br; r < r_end; ++r) {
                    const int *row_ptr = matrix + (ptrdiff_t)r * (ptrdiff_t)stride + bc;
                    for (int c = 0; c < width; ++c) {
                        sum += (long long)row_ptr[c];
                    }
                    count += width;
                }
            }

            int avg = (count > 0) ? (int)(sum / (long long)count) : 0;
            if (avg < 0) avg = 0;
            if (avg > 100) avg = 100;
            bins[avg] += 1;
        }
    }

    int mode = 0;
    int times = bins[0];
    for (int i = 1; i <= 100; ++i) {
        if (bins[i] > times) {
            times = bins[i];
            mode = i;
        }
    }

    return mode;
}
