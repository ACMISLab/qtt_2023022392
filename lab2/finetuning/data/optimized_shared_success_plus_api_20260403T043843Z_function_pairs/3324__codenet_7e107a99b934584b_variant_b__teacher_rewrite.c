/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3324
 * Dataset record id: teacher::codenet_7e107a99b934584b_variant_b::grounded_direct_v1
 * sample_id: codenet_7e107a99b934584b_variant_b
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
int box_blur3x3(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int count = 0;

            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += src[rr * cols + cc];
                            count++;
                        }
                        cc++;
                    }
                }
                rr++;
            }

            dst[r * cols + c] = sum / count;
            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int box_blur3x3(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + r * cols;

        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int count = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr >= 0 && rr < rows) {
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc >= 0 && cc < cols) {
                                sum += src[rr * cols + cc];
                                ++count;
                            }
                        }
                    }
                }
                drow[c] = sum / count;
            }
            continue;
        }

        {
            int c = 0;
            int sum = 0;
            int count = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c; cc <= c + 1; ++cc) {
                    if (cc >= 0 && cc < cols) {
                        sum += src[rr * cols + cc];
                        ++count;
                    }
                }
            }
            drow[c] = sum / count;
        }

        const int *rowm1 = src + (r - 1) * cols;
        const int *row0 = src + r * cols;
        const int *rowp1 = src + (r + 1) * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t a00 = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + c - 1), vl);
            vint32m1_t a01 = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + c), vl);
            vint32m1_t a02 = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + c + 1), vl);

            vint32m1_t a10 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c - 1), vl);
            vint32m1_t a11 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t a12 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);

            vint32m1_t a20 = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + c - 1), vl);
            vint32m1_t a21 = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + c), vl);
            vint32m1_t a22 = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + c + 1), vl);

            vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
            acc = __riscv_vadd_vv_i32m1(acc, a00, vl);
            acc = __riscv_vadd_vv_i32m1(acc, a01, vl);
            acc = __riscv_vadd_vv_i32m1(acc, a02, vl);
            acc = __riscv_vadd_vv_i32m1(acc, a10, vl);
            acc = __riscv_vadd_vv_i32m1(acc, a11, vl);
            acc = __riscv_vadd_vv_i32m1(acc, a12, vl);
            acc = __riscv_vadd_vv_i32m1(acc, a20, vl);
            acc = __riscv_vadd_vv_i32m1(acc, a21, vl);
            acc = __riscv_vadd_vv_i32m1(acc, a22, vl);

            acc = __riscv_vdiv_vx_i32m1(acc, 9, vl);
            __riscv_vse32_v_i32m1((int32_t *)(drow + c), acc, vl);

            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int sum = 0;
            int count = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c_last - 1; cc <= c_last; ++cc) {
                    if (cc >= 0 && cc < cols) {
                        sum += src[rr * cols + cc];
                        ++count;
                    }
                }
            }
            drow[c_last] = sum / count;
        }
    }

    return 0;
}
