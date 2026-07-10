/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2365
 * Dataset record id: teacher::codenet_55e82f9f1cb5c4f6_variant_b::grounded_direct_v1
 * sample_id: codenet_55e82f9f1cb5c4f6_variant_b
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
void median3x3_filter_int(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[r * dst_stride + c] = src[r * src_stride + c];
                continue;
            }

            int window[9];
            int k = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *base = src + (r + dr) * src_stride + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    window[k++] = base[dc];
                }
            }

            for (int i = 1; i < 9; ++i) {
                int key = window[i];
                int j = i - 1;
                while (j >= 0 && window[j] > key) {
                    window[j + 1] = window[j];
                    --j;
                }
                window[j + 1] = key;
            }

            dst[r * dst_stride + c] = window[4];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void median3x3_filter_int(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + c), v, vl);
            c += (int)vl;
        }
    }

    if (rows == 1) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *src_rowm1 = src + (r - 1) * src_stride;
        const int *src_row0 = src + r * src_stride;
        const int *src_rowp1 = src + (r + 1) * src_stride;
        int *dst_row = dst + r * dst_stride;

        dst_row[0] = src_row0[0];
        if (cols > 1) {
            dst_row[cols - 1] = src_row0[cols - 1];
        }

        if (cols > 2) {
            int inner = cols - 2;
            for (int off = 0; off < inner; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(inner - off));
                const int c = 1 + off;

                const int32_t *p0 = (const int32_t *)(src_rowm1 + c);
                const int32_t *p1 = (const int32_t *)(src_row0 + c);
                const int32_t *p2 = (const int32_t *)(src_rowp1 + c);

                vint32m1_t v0 = __riscv_vle32_v_i32m1(p0 - 1, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(p0, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(p0 + 1, vl);
                vint32m1_t v3 = __riscv_vle32_v_i32m1(p1 - 1, vl);
                vint32m1_t v4 = __riscv_vle32_v_i32m1(p1, vl);
                vint32m1_t v5 = __riscv_vle32_v_i32m1(p1 + 1, vl);
                vint32m1_t v6 = __riscv_vle32_v_i32m1(p2 - 1, vl);
                vint32m1_t v7 = __riscv_vle32_v_i32m1(p2, vl);
                vint32m1_t v8 = __riscv_vle32_v_i32m1(p2 + 1, vl);

                {
                    vint32m1_t t = v0;
                    v0 = __riscv_vmin_vv_i32m1(v0, v1, vl);
                    v1 = __riscv_vmax_vv_i32m1(t, v1, vl);
                }
                {
                    vint32m1_t t = v1;
                    v1 = __riscv_vmin_vv_i32m1(v1, v2, vl);
                    v2 = __riscv_vmax_vv_i32m1(t, v2, vl);
                }
                {
                    vint32m1_t t = v2;
                    v2 = __riscv_vmin_vv_i32m1(v2, v3, vl);
                    v3 = __riscv_vmax_vv_i32m1(t, v3, vl);
                }
                {
                    vint32m1_t t = v3;
                    v3 = __riscv_vmin_vv_i32m1(v3, v4, vl);
                    v4 = __riscv_vmax_vv_i32m1(t, v4, vl);
                }
                {
                    vint32m1_t t = v4;
                    v4 = __riscv_vmin_vv_i32m1(v4, v5, vl);
                    v5 = __riscv_vmax_vv_i32m1(t, v5, vl);
                }
                {
                    vint32m1_t t = v5;
                    v5 = __riscv_vmin_vv_i32m1(v5, v6, vl);
                    v6 = __riscv_vmax_vv_i32m1(t, v6, vl);
                }
                {
                    vint32m1_t t = v6;
                    v6 = __riscv_vmin_vv_i32m1(v6, v7, vl);
                    v7 = __riscv_vmax_vv_i32m1(t, v7, vl);
                }
                {
                    vint32m1_t t = v7;
                    v7 = __riscv_vmin_vv_i32m1(v7, v8, vl);
                    v8 = __riscv_vmax_vv_i32m1(t, v8, vl);
                }

                {
                    vint32m1_t t = v0;
                    v0 = __riscv_vmin_vv_i32m1(v0, v1, vl);
                    v1 = __riscv_vmax_vv_i32m1(t, v1, vl);
                }
                {
                    vint32m1_t t = v1;
                    v1 = __riscv_vmin_vv_i32m1(v1, v2, vl);
                    v2 = __riscv_vmax_vv_i32m1(t, v2, vl);
                }
                {
                    vint32m1_t t = v2;
                    v2 = __riscv_vmin_vv_i32m1(v2, v3, vl);
                    v3 = __riscv_vmax_vv_i32m1(t, v3, vl);
                }
                {
                    vint32m1_t t = v3;
                    v3 = __riscv_vmin_vv_i32m1(v3, v4, vl);
                    v4 = __riscv_vmax_vv_i32m1(t, v4, vl);
                }
                {
                    vint32m1_t t = v4;
                    v4 = __riscv_vmin_vv_i32m1(v4, v5, vl);
                    v5 = __riscv_vmax_vv_i32m1(t, v5, vl);
                }
                {
                    vint32m1_t t = v5;
                    v5 = __riscv_vmin_vv_i32m1(v5, v6, vl);
                    v6 = __riscv_vmax_vv_i32m1(t, v6, vl);
                }
                {
                    vint32m1_t t = v6;
                    v6 = __riscv_vmin_vv_i32m1(v6, v7, vl);
                    v7 = __riscv_vmax_vv_i32m1(t, v7, vl);
                }

                {
                    vint32m1_t t = v0;
                    v0 = __riscv_vmin_vv_i32m1(v0, v1, vl);
                    v1 = __riscv_vmax_vv_i32m1(t, v1, vl);
                }
                {
                    vint32m1_t t = v1;
                    v1 = __riscv_vmin_vv_i32m1(v1, v2, vl);
                    v2 = __riscv_vmax_vv_i32m1(t, v2, vl);
                }
                {
                    vint32m1_t t = v2;
                    v2 = __riscv_vmin_vv_i32m1(v2, v3, vl);
                    v3 = __riscv_vmax_vv_i32m1(t, v3, vl);
                }
                {
                    vint32m1_t t = v3;
                    v3 = __riscv_vmin_vv_i32m1(v3, v4, vl);
                    v4 = __riscv_vmax_vv_i32m1(t, v4, vl);
                }
                {
                    vint32m1_t t = v4;
                    v4 = __riscv_vmin_vv_i32m1(v4, v5, vl);
                    v5 = __riscv_vmax_vv_i32m1(t, v5, vl);
                }
                {
                    vint32m1_t t = v5;
                    v5 = __riscv_vmin_vv_i32m1(v5, v6, vl);
                    v6 = __riscv_vmax_vv_i32m1(t, v6, vl);
                }

                {
                    vint32m1_t t = v0;
                    v0 = __riscv_vmin_vv_i32m1(v0, v1, vl);
                    v1 = __riscv_vmax_vv_i32m1(t, v1, vl);
                }
                {
                    vint32m1_t t = v1;
                    v1 = __riscv_vmin_vv_i32m1(v1, v2, vl);
                    v2 = __riscv_vmax_vv_i32m1(t, v2, vl);
                }
                {
                    vint32m1_t t = v2;
                    v2 = __riscv_vmin_vv_i32m1(v2, v3, vl);
                    v3 = __riscv_vmax_vv_i32m1(t, v3, vl);
                }
                {
                    vint32m1_t t = v3;
                    v3 = __riscv_vmin_vv_i32m1(v3, v4, vl);
                    v4 = __riscv_vmax_vv_i32m1(t, v4, vl);
                }
                {
                    vint32m1_t t = v4;
                    v4 = __riscv_vmin_vv_i32m1(v4, v5, vl);
                    v5 = __riscv_vmax_vv_i32m1(t, v5, vl);
                }

                {
                    vint32m1_t t = v0;
                    v0 = __riscv_vmin_vv_i32m1(v0, v1, vl);
                    v1 = __riscv_vmax_vv_i32m1(t, v1, vl);
                }
                {
                    vint32m1_t t = v1;
                    v1 = __riscv_vmin_vv_i32m1(v1, v2, vl);
                    v2 = __riscv_vmax_vv_i32m1(t, v2, vl);
                }
                {
                    vint32m1_t t = v2;
                    v2 = __riscv_vmin_vv_i32m1(v2, v3, vl);
                    v3 = __riscv_vmax_vv_i32m1(t, v3, vl);
                }
                {
                    vint32m1_t t = v3;
                    v3 = __riscv_vmin_vv_i32m1(v3, v4, vl);
                    v4 = __riscv_vmax_vv_i32m1(t, v4, vl);
                }

                {
                    vint32m1_t t = v0;
                    v0 = __riscv_vmin_vv_i32m1(v0, v1, vl);
                    v1 = __riscv_vmax_vv_i32m1(t, v1, vl);
                }
                {
                    vint32m1_t t = v1;
                    v1 = __riscv_vmin_vv_i32m1(v1, v2, vl);
                    v2 = __riscv_vmax_vv_i32m1(t, v2, vl);
                }
                {
                    vint32m1_t t = v2;
                    v2 = __riscv_vmin_vv_i32m1(v2, v3, vl);
                    v3 = __riscv_vmax_vv_i32m1(t, v3, vl);
                }

                {
                    vint32m1_t t = v0;
                    v0 = __riscv_vmin_vv_i32m1(v0, v1, vl);
                    v1 = __riscv_vmax_vv_i32m1(t, v1, vl);
                }
                {
                    vint32m1_t t = v1;
                    v1 = __riscv_vmin_vv_i32m1(v1, v2, vl);
                    v2 = __riscv_vmax_vv_i32m1(t, v2, vl);
                }

                {
                    vint32m1_t t = v0;
                    v0 = __riscv_vmin_vv_i32m1(v0, v1, vl);
                    v1 = __riscv_vmax_vv_i32m1(t, v1, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), v4, vl);
                off += (int)vl;
            }
        }
    }

    {
        int c = 0;
        const int *src_row = src + (rows - 1) * src_stride;
        int *dst_row = dst + (rows - 1) * dst_stride;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), v, vl);
            c += (int)vl;
        }
    }
}
