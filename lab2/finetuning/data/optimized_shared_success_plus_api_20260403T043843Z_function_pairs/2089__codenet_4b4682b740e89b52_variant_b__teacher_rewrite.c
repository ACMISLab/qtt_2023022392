/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2089
 * Dataset record id: teacher::codenet_4b4682b740e89b52_variant_b::grounded_direct_v1
 * sample_id: codenet_4b4682b740e89b52_variant_b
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
long long max_mirrored_ring_sum(const int *mat, int rows, int cols) {
    if (mat == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long best = mat[0];
    int r = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int radius = 0;
            long long acc = 0;

            while (1) {
                int top = r - radius;
                int bottom = r + radius;
                int left = c - radius;
                int right = c + radius;

                if (top < 0 || bottom >= rows || left < 0 || right >= cols) {
                    break;
                }

                int valid = 1;
                int x = left;
                while (x <= right) {
                    int a = mat[top * cols + x];
                    int b = mat[bottom * cols + (left + right - x)];
                    if (a != b) {
                        valid = 0;
                        break;
                    }
                    x++;
                }

                int y = top + 1;
                while (valid && y < bottom) {
                    int a = mat[y * cols + left];
                    int b = mat[(top + bottom - y) * cols + right];
                    if (a != b) {
                        valid = 0;
                        break;
                    }
                    y++;
                }

                if (!valid) {
                    break;
                }

                if (radius == 0) {
                    acc += mat[r * cols + c];
                } else {
                    x = left;
                    while (x <= right) {
                        acc += mat[top * cols + x];
                        acc += mat[bottom * cols + x];
                        x++;
                    }

                    y = top + 1;
                    while (y < bottom) {
                        acc += mat[y * cols + left];
                        acc += mat[y * cols + right];
                        y++;
                    }
                }

                if (acc > best) {
                    best = acc;
                }

                radius++;
            }

            c++;
        }
        r++;
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_mirrored_ring_sum(const int *mat, int rows, int cols)
{
    if (mat == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long best = mat[0];
    int r = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int radius = 0;
            long long acc = 0;

            while (1) {
                int top = r - radius;
                int bottom = r + radius;
                int left = c - radius;
                int right = c + radius;

                if (top < 0 || bottom >= rows || left < 0 || right >= cols) {
                    break;
                }

                int valid = 1;
                int x = left;
                while (x <= right) {
                    int a = mat[top * cols + x];
                    int b = mat[bottom * cols + (left + right - x)];
                    if (a != b) {
                        valid = 0;
                        break;
                    }
                    x++;
                }

                int y = top + 1;
                while (valid && y < bottom) {
                    int a = mat[y * cols + left];
                    int b = mat[(top + bottom - y) * cols + right];
                    if (a != b) {
                        valid = 0;
                        break;
                    }
                    y++;
                }

                if (!valid) {
                    break;
                }

                if (radius == 0) {
                    acc += mat[r * cols + c];
                } else {
                    int len = right - left + 1;
                    const int *top_row = mat + top * cols + left;
                    const int *bottom_row = mat + bottom * cols + left;
                    const ptrdiff_t row_stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);

                    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
                    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
                    long long tail_sum = 0;
                    const int vlmax_i = (int)vlmax;

                    int off = 0;
                    while (off + vlmax_i <= len) {
                        vint32m1_t vtop = __riscv_vle32_v_i32m1((const int32_t *)(top_row + off), vlmax);
                        vint32m1_t vbottom = __riscv_vle32_v_i32m1((const int32_t *)(bottom_row + off), vlmax);
                        vint64m2_t vsum = __riscv_vwadd_vv_i64m2(vtop, vbottom, vlmax);
                        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vsum, vlmax);
                        off += vlmax_i;
                    }
                    while (off < len) {
                        tail_sum += (long long)top_row[off] + (long long)bottom_row[off];
                        off++;
                    }

                    int h = bottom - top - 1;
                    int oy = 0;
                    while (oy + vlmax_i <= h) {
                        const int32_t *lbase = (const int32_t *)(mat + (top + 1 + oy) * cols + left);
                        const int32_t *rbase = (const int32_t *)(mat + (top + 1 + oy) * cols + right);
                        vint32m1_t vleft = __riscv_vlse32_v_i32m1(lbase, row_stride_bytes, vlmax);
                        vint32m1_t vright = __riscv_vlse32_v_i32m1(rbase, row_stride_bytes, vlmax);
                        vint64m2_t vsum = __riscv_vwadd_vv_i64m2(vleft, vright, vlmax);
                        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vsum, vlmax);
                        oy += vlmax_i;
                    }
                    while (oy < h) {
                        int yy = top + 1 + oy;
                        tail_sum += (long long)mat[yy * cols + left] + (long long)mat[yy * cols + right];
                        oy++;
                    }

                    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vinit, vlmax);
                    int64_t partial[1];
                    __riscv_vse64_v_i64m1(partial, vred, 1);
                    acc += (long long)partial[0] + tail_sum;
                }

                if (acc > best) {
                    best = acc;
                }

                radius++;
            }

            c++;
        }
        r++;
    }

    return best;
}
