/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1381
 * Dataset record id: teacher::codenet_31831b83b73a8c02_variant_b::grounded_direct_v1
 * sample_id: codenet_31831b83b73a8c02_variant_b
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
void mirror_box_filter_3x3(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int mirrored_c = cols - 1 - c;
            int sum = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                const int *row_ptr = src + nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = mirrored_c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum += *(row_ptr + nc);
                    ++count;
                }
            }

            dst[r * cols + c] = (count > 0) ? (sum / count) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mirror_box_filter_3x3(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int mirrored_c = cols - 1 - c;
                int sum = 0;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) continue;
                    const int *row_ptr = src + nr * cols;

                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = mirrored_c + dc;
                        if (nc < 0 || nc >= cols) continue;
                        sum += row_ptr[nc];
                        ++count;
                    }
                }

                dst[r * cols + c] = (count > 0) ? (sum / count) : 0;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int mirrored_c = cols - 1 - c;
        int sum = 0;
        int count = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            int nr = 0 + dr;
            if (nr < 0 || nr >= rows) continue;
            const int *row_ptr = src + nr * cols;

            for (int dc = -1; dc <= 1; ++dc) {
                int nc = mirrored_c + dc;
                if (nc < 0 || nc >= cols) continue;
                sum += row_ptr[nc];
                ++count;
            }
        }

        dst[0 * cols + c] = (count > 0) ? (sum / count) : 0;
    }

    for (int c = 0; c < cols; ++c) {
        int mirrored_c = cols - 1 - c;
        int sum = 0;
        int count = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            int nr = (rows - 1) + dr;
            if (nr < 0 || nr >= rows) continue;
            const int *row_ptr = src + nr * cols;

            for (int dc = -1; dc <= 1; ++dc) {
                int nc = mirrored_c + dc;
                if (nc < 0 || nc >= cols) continue;
                sum += row_ptr[nc];
                ++count;
            }
        }

        dst[(rows - 1) * cols + c] = (count > 0) ? (sum / count) : 0;
    }

    for (int r = 1; r <= rows - 2; ++r) {
        {
            int c = 0;
            int mirrored_c = cols - 1 - c;
            int sum = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                const int *row_ptr = src + nr * cols;

                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = mirrored_c + dc;
                    if (nc < 0 || nc >= cols) continue;
                    sum += row_ptr[nc];
                    ++count;
                }
            }

            dst[r * cols + c] = (count > 0) ? (sum / count) : 0;
        }

        {
            int c = cols - 1;
            int mirrored_c = cols - 1 - c;
            int sum = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                const int *row_ptr = src + nr * cols;

                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = mirrored_c + dc;
                    if (nc < 0 || nc >= cols) continue;
                    sum += row_ptr[nc];
                    ++count;
                }
            }

            dst[r * cols + c] = (count > 0) ? (sum / count) : 0;
        }

        int mc = 1;
        ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int32_t);
        while (mc <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - mc));

            const int32_t *p0 = (const int32_t *)(src + (r - 1) * cols + (mc - 1));
            const int32_t *p1 = (const int32_t *)(src + (r + 0) * cols + (mc - 1));
            const int32_t *p2 = (const int32_t *)(src + (r + 1) * cols + (mc - 1));

            vint32m1_t r0a = __riscv_vle32_v_i32m1(p0 + 0, vl);
            vint32m1_t r0b = __riscv_vle32_v_i32m1(p0 + 1, vl);
            vint32m1_t r0c = __riscv_vle32_v_i32m1(p0 + 2, vl);
            vint32m1_t s0 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(r0a, r0b, vl), r0c, vl);

            vint32m1_t r1a = __riscv_vle32_v_i32m1(p1 + 0, vl);
            vint32m1_t r1b = __riscv_vle32_v_i32m1(p1 + 1, vl);
            vint32m1_t r1c = __riscv_vle32_v_i32m1(p1 + 2, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(r1a, r1b, vl), r1c, vl);

            vint32m1_t r2a = __riscv_vle32_v_i32m1(p2 + 0, vl);
            vint32m1_t r2b = __riscv_vle32_v_i32m1(p2 + 1, vl);
            vint32m1_t r2c = __riscv_vle32_v_i32m1(p2 + 2, vl);
            vint32m1_t s2 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(r2a, r2b, vl), r2c, vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(s0, s1, vl), s2, vl);
            vint32m1_t outv = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(dst + r * cols + (cols - 1 - mc)), neg_stride, outv, vl);

            mc += (int)vl;
        }
    }
}
