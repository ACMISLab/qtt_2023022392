/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0499
 * Dataset record id: teacher::codenet_0e8740dd3fc7abbc_variant_b::grounded_direct_v1
 * sample_id: codenet_0e8740dd3fc7abbc_variant_b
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
void matrix_rank_blend_3x3(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        const int *srow = src + r * src_stride;
        int *drow = dst + r * dst_stride;
        while (c < cols) {
            drow[c] = srow[c];
            c++;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int patch[9];
            int k = 0;
            int dr = -1;
            while (dr <= 1) {
                const int *base = src + (r + dr) * src_stride + (c - 1);
                int dc = 0;
                while (dc < 3) {
                    patch[k] = base[dc];
                    k++;
                    dc++;
                }
                dr++;
            }

            int pos = 1;
            while (pos < 9) {
                int pick = patch[pos];
                int scan = pos - 1;
                while (scan >= 0) {
                    if (patch[scan] >= pick) {
                        break;
                    }
                    patch[scan + 1] = patch[scan];
                    scan--;
                }
                patch[scan + 1] = pick;
                pos++;
            }

            dst[r * dst_stride + c] = (patch[0] + patch[1] + patch[2] + patch[4]) / 4;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_rank_blend_3x3(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    size_t src_elems = (size_t)rows * (size_t)src_stride;
    size_t dst_elems = (size_t)rows * (size_t)dst_stride;
    const char *src0 = (const char *)src;
    const char *dst0 = (const char *)dst;
    const char *src1 = src0 + src_elems * sizeof(int);
    const char *dst1 = dst0 + dst_elems * sizeof(int);
    bool overlap = (src0 < dst1) && (dst0 < src1);

    for (int r = 0; r < rows; ++r) {
        const int *srow = src + r * src_stride;
        int *drow = dst + r * dst_stride;
        if (overlap) {
            for (int c = 0; c < cols; ++c) {
                drow[c] = srow[c];
            }
        } else {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1(srow + c, vl);
                __riscv_vse32_v_i32m1(drow + c, v, vl);
                c += (int)vl;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m1 = src + (r - 1) * src_stride;
        const int *row_0 = src + r * src_stride;
        const int *row_p1 = src + (r + 1) * src_stride;
        int *drow = dst + r * dst_stride;

        for (int c = 1; c < cols - 1; ++c) {
            int patch[9];
            patch[0] = row_m1[c - 1];
            patch[1] = row_m1[c];
            patch[2] = row_m1[c + 1];
            patch[3] = row_0[c - 1];
            patch[4] = row_0[c];
            patch[5] = row_0[c + 1];
            patch[6] = row_p1[c - 1];
            patch[7] = row_p1[c];
            patch[8] = row_p1[c + 1];

            for (int pos = 1; pos < 9; ++pos) {
                int pick = patch[pos];
                int scan = pos - 1;
                while (scan >= 0) {
                    if (patch[scan] >= pick) {
                        break;
                    }
                    patch[scan + 1] = patch[scan];
                    --scan;
                }
                patch[scan + 1] = pick;
            }

            drow[c] = (patch[0] + patch[1] + patch[2] + patch[4]) / 4;
        }
    }
}
