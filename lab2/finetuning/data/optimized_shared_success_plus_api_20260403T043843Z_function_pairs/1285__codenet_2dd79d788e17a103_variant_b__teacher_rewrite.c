/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1285
 * Dataset record id: teacher::codenet_2dd79d788e17a103_variant_b::grounded_direct_v1
 * sample_id: codenet_2dd79d788e17a103_variant_b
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
int find_largest_axis_symmetric_square(const int *mat, int rows, int cols, int *out_top, int *out_left) {
    int best_side = 0;
    int best_top = -1;
    int best_left = -1;
    int cr, cc;

    if (rows <= 0 || cols <= 0 || mat == 0) {
        if (out_top) *out_top = -1;
        if (out_left) *out_left = -1;
        return 0;
    }

    for (cr = 0; cr < rows; ++cr) {
        for (cc = 0; cc < cols; ++cc) {
            int radius = 0;

            while (cr - radius >= 0 && cr + radius < rows &&
                   cc - radius >= 0 && cc + radius < cols) {
                int ok = 1;
                int r, c, d;

                for (r = cr - radius; r <= cr + radius && ok; ++r) {
                    for (d = 1; d <= radius; ++d) {
                        int left_v = mat[r * cols + (cc - d)];
                        int right_v = mat[r * cols + (cc + d)];
                        if (left_v != right_v) {
                            ok = 0;
                            break;
                        }
                    }
                }

                for (c = cc - radius; c <= cc + radius && ok; ++c) {
                    for (d = 1; d <= radius; ++d) {
                        int up_v = mat[(cr - d) * cols + c];
                        int down_v = mat[(cr + d) * cols + c];
                        if (up_v != down_v) {
                            ok = 0;
                            break;
                        }
                    }
                }

                if (!ok) {
                    break;
                }

                if (2 * radius + 1 > best_side) {
                    best_side = 2 * radius + 1;
                    best_top = cr - radius;
                    best_left = cc - radius;
                }

                ++radius;
            }
        }
    }

    if (out_top) *out_top = best_top;
    if (out_left) *out_left = best_left;
    return best_side;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_largest_axis_symmetric_square(const int *mat, int rows, int cols, int *out_top, int *out_left)
{
    int best_side = 0;
    int best_top = -1;
    int best_left = -1;

    if (rows <= 0 || cols <= 0 || mat == 0) {
        if (out_top) *out_top = -1;
        if (out_left) *out_left = -1;
        return 0;
    }

    for (int cr = 0; cr < rows; ++cr) {
        for (int cc = 0; cc < cols; ++cc) {
            int radius = 0;

            while (cr - radius >= 0 && cr + radius < rows &&
                   cc - radius >= 0 && cc + radius < cols) {
                int ok = 1;

                for (int r = cr - radius; r <= cr + radius && ok; ++r) {
                    const int *row = mat + r * cols;
                    int done = 0;
                    while (done < radius) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(radius - done));
                        int d_start = done + 1;
                        const int32_t *left_base = (const int32_t *)(row + (cc - d_start));
                        const int32_t *right_base = (const int32_t *)(row + (cc + d_start));

                        vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_base, (ptrdiff_t)-((ptrdiff_t)sizeof(int32_t)), vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(right_base, vl);
                        vbool32_t mm = __riscv_vmsne_vv_i32m1_b32(vleft, vright, vl);
                        if (__riscv_vcpop_m_b32(mm, vl) != 0) {
                            ok = 0;
                            break;
                        }

                        done += (int)vl;
                    }
                }

                for (int c = cc - radius; c <= cc + radius && ok; ++c) {
                    int done = 0;
                    ptrdiff_t row_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
                    while (done < radius) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(radius - done));
                        int d_start = done + 1;
                        const int32_t *up_base = (const int32_t *)(mat + (cr - d_start) * cols + c);
                        const int32_t *down_base = (const int32_t *)(mat + (cr + d_start) * cols + c);

                        vint32m1_t vup = __riscv_vlse32_v_i32m1(up_base, -row_stride, vl);
                        vint32m1_t vdown = __riscv_vlse32_v_i32m1(down_base, row_stride, vl);
                        vbool32_t mm = __riscv_vmsne_vv_i32m1_b32(vup, vdown, vl);
                        if (__riscv_vcpop_m_b32(mm, vl) != 0) {
                            ok = 0;
                            break;
                        }

                        done += (int)vl;
                    }
                }

                if (!ok) {
                    break;
                }

                if (2 * radius + 1 > best_side) {
                    best_side = 2 * radius + 1;
                    best_top = cr - radius;
                    best_left = cc - radius;
                }

                ++radius;
            }
        }
    }

    if (out_top) *out_top = best_top;
    if (out_left) *out_left = best_left;
    return best_side;
}
