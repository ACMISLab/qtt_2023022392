/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6444
 * Dataset record id: teacher::codenet_86c5441ba58ca803_variant_b::profile_specialized_v1
 * sample_id: codenet_86c5441ba58ca803_variant_b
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
void rank_blend_3x3(const int *src, int *dst, int rows, int cols) {
    int r, c, dr, dc;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[r * cols + c] = src[r * cols + c];
            } else {
                int ordered[9];
                int count = 0;
                int sum = 0;

                for (dr = -1; dr <= 1; ++dr) {
                    int base = (r + dr) * cols;
                    for (dc = -1; dc <= 1; ++dc) {
                        int v = src[base + (c + dc)];
                        int k = count - 1;
                        while (k >= 0 && ordered[k] < v) {
                            ordered[k + 1] = ordered[k];
                            --k;
                        }
                        ordered[k + 1] = v;
                        ++count;
                        sum += v;
                    }
                }

                dst[r * cols + c] = ordered[4] + (sum - ordered[0] - ordered[8]) / 7;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rank_blend_3x3(const int *src, int *dst, int rows, int cols)
{
    int r, c;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (r = 0; r < rows; ++r) {
            const int *srow = src + r * cols;
            int *drow = dst + r * cols;
            for (c = 0; c < cols; ++c) {
                drow[c] = srow[c];
            }
        }
        return;
    }

    for (c = 0; c < cols; ++c) {
        dst[c] = src[c];
        dst[(rows - 1) * cols + c] = src[(rows - 1) * cols + c];
    }

    for (r = 1; r < rows - 1; ++r) {
        const int *row_prev = src + (r - 1) * cols;
        const int *row_cur = src + r * cols;
        const int *row_next = src + (r + 1) * cols;
        int *drow = dst + r * cols;

        drow[0] = row_cur[0];
        drow[cols - 1] = row_cur[cols - 1];

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c - 1), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c), vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c + 1), vl);
            vint32m1_t a3 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c - 1), vl);
            vint32m1_t a4 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c), vl);
            vint32m1_t a5 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c + 1), vl);
            vint32m1_t a6 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c - 1), vl);
            vint32m1_t a7 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c), vl);
            vint32m1_t a8 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c + 1), vl);

            vint32m1_t vs = __riscv_vadd_vv_i32m1(a0, a1, vl);
            vs = __riscv_vadd_vv_i32m1(vs, a2, vl);
            vs = __riscv_vadd_vv_i32m1(vs, a3, vl);
            vs = __riscv_vadd_vv_i32m1(vs, a4, vl);
            vs = __riscv_vadd_vv_i32m1(vs, a5, vl);
            vs = __riscv_vadd_vv_i32m1(vs, a6, vl);
            vs = __riscv_vadd_vv_i32m1(vs, a7, vl);
            vs = __riscv_vadd_vv_i32m1(vs, a8, vl);

#define CSWAP(x, y)                         \
    do {                                    \
        vint32m1_t lo = __riscv_vmin_vv_i32m1((x), (y), vl); \
        vint32m1_t hi = __riscv_vmax_vv_i32m1((x), (y), vl); \
        (x) = lo;                           \
        (y) = hi;                           \
    } while (0)

            CSWAP(a0, a1);
            CSWAP(a1, a2);
            CSWAP(a2, a3);
            CSWAP(a3, a4);
            CSWAP(a4, a5);
            CSWAP(a5, a6);
            CSWAP(a6, a7);
            CSWAP(a7, a8);

            CSWAP(a0, a1);
            CSWAP(a1, a2);
            CSWAP(a2, a3);
            CSWAP(a3, a4);
            CSWAP(a4, a5);
            CSWAP(a5, a6);
            CSWAP(a6, a7);

            CSWAP(a0, a1);
            CSWAP(a1, a2);
            CSWAP(a2, a3);
            CSWAP(a3, a4);
            CSWAP(a4, a5);
            CSWAP(a5, a6);

            CSWAP(a0, a1);
            CSWAP(a1, a2);
            CSWAP(a2, a3);
            CSWAP(a3, a4);
            CSWAP(a4, a5);

            CSWAP(a0, a1);
            CSWAP(a1, a2);
            CSWAP(a2, a3);
            CSWAP(a3, a4);

            CSWAP(a0, a1);
            CSWAP(a1, a2);
            CSWAP(a2, a3);

            CSWAP(a0, a1);
            CSWAP(a1, a2);

            CSWAP(a0, a1);

#undef CSWAP

            vint32m1_t trim = __riscv_vsub_vv_i32m1(vs, a0, vl);
            trim = __riscv_vsub_vv_i32m1(trim, a8, vl);
            trim = __riscv_vdiv_vx_i32m1(trim, 7, vl);
            vint32m1_t out = __riscv_vadd_vv_i32m1(a4, trim, vl);
            __riscv_vse32_v_i32m1((int32_t *)(drow + c), out, vl);

            c += (int)vl;
        }
    }
}
