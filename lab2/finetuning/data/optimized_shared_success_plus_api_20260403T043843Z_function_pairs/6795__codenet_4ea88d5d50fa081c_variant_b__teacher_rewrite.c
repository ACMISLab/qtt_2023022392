/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6795
 * Dataset record id: teacher::codenet_4ea88d5d50fa081c_variant_b::grounded_direct_v1
 * sample_id: codenet_4ea88d5d50fa081c_variant_b
 * split: val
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
int largest_symmetric_submatrix(const int *a, int rows, int cols, int stride,
                                int *top_out, int *left_out, int *bottom_out, int *right_out) {
    int r, c;
    int best_size = 0;
    int best_top = 0, best_left = 0, best_bottom = -1, best_right = -1;

    if (rows <= 0 || cols <= 0 || stride <= 0 || a == 0) {
        if (top_out) *top_out = 0;
        if (left_out) *left_out = 0;
        if (bottom_out) *bottom_out = -1;
        if (right_out) *right_out = -1;
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int size = 1;
            int radius;
            int limit_r = r < (rows - 1 - r) ? r : (rows - 1 - r);
            int limit_c = c < (cols - 1 - c) ? c : (cols - 1 - c);
            int max_radius = limit_r < limit_c ? limit_r : limit_c;

            for (radius = 1; radius <= max_radius; ++radius) {
                int top = r - radius;
                int bottom = r + radius;
                int left = c - radius;
                int right = c + radius;
                int x;
                int ok = 1;

                for (x = 0; x <= 2 * radius; ++x) {
                    int v_top = a[top * stride + (left + x)];
                    int v_bottom = a[bottom * stride + (right - x)];
                    if (v_top != v_bottom) {
                        ok = 0;
                        break;
                    }
                }

                if (ok) {
                    for (x = 1; x < 2 * radius; ++x) {
                        int v_left = a[(top + x) * stride + left];
                        int v_right = a[(bottom - x) * stride + right];
                        if (v_left != v_right) {
                            ok = 0;
                            break;
                        }
                    }
                }

                if (!ok) {
                    break;
                }

                size = 2 * radius + 1;
            }

            if (size > best_size) {
                int d = (size - 1) / 2;
                best_size = size;
                best_top = r - d;
                best_left = c - d;
                best_bottom = r + d;
                best_right = c + d;
            }
        }
    }

    if (top_out) *top_out = best_top;
    if (left_out) *left_out = best_left;
    if (bottom_out) *bottom_out = best_bottom;
    if (right_out) *right_out = best_right;

    return best_size;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int largest_symmetric_submatrix(const int *a, int rows, int cols, int stride, int *top_out, int *left_out, int *bottom_out, int *right_out)
{
    int r, c;
    int best_size = 0;
    int best_top = 0, best_left = 0, best_bottom = -1, best_right = -1;

    if (rows <= 0 || cols <= 0 || stride <= 0 || a == 0) {
        if (top_out) *top_out = 0;
        if (left_out) *left_out = 0;
        if (bottom_out) *bottom_out = -1;
        if (right_out) *right_out = -1;
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int size = 1;
            int limit_r = r < (rows - 1 - r) ? r : (rows - 1 - r);
            int limit_c = c < (cols - 1 - c) ? c : (cols - 1 - c);
            int max_radius = limit_r < limit_c ? limit_r : limit_c;
            int radius;

            for (radius = 1; radius <= max_radius; ++radius) {
                int top = r - radius;
                int bottom = r + radius;
                int left = c - radius;
                int right = c + radius;
                int ok = 1;
                int span = 2 * radius;

                {
                    int x = 0;
                    while (x <= span) {
                        int remain = span + 1 - x;
                        size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
                        const int32_t *top_ptr = (const int32_t *)(a + top * stride + (left + x));
                        const int32_t *bottom_ptr = (const int32_t *)(a + bottom * stride + (right - x));
                        vint32m1_t vtop = __riscv_vle32_v_i32m1(top_ptr, vl);
                        vint32m1_t vbottom = __riscv_vlse32_v_i32m1(bottom_ptr, -(ptrdiff_t)sizeof(int), vl);
                        vbool32_t mneq = __riscv_vmsne_vv_i32m1_b32(vtop, vbottom, vl);
                        if (__riscv_vcpop_m_b32(mneq, vl) != 0) {
                            ok = 0;
                            break;
                        }
                        x += (int)vl;
                    }
                }

                if (ok) {
                    int x = 1;
                    ptrdiff_t row_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
                    while (x < span) {
                        int remain = span - x;
                        size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
                        const int32_t *left_ptr = (const int32_t *)(a + (top + x) * stride + left);
                        const int32_t *right_ptr = (const int32_t *)(a + (bottom - x) * stride + right);
                        vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_ptr, row_byte_stride, vl);
                        vint32m1_t vright = __riscv_vlse32_v_i32m1(right_ptr, -row_byte_stride, vl);
                        vbool32_t mneq = __riscv_vmsne_vv_i32m1_b32(vleft, vright, vl);
                        if (__riscv_vcpop_m_b32(mneq, vl) != 0) {
                            ok = 0;
                            break;
                        }
                        x += (int)vl;
                    }
                }

                if (!ok) {
                    break;
                }

                size = 2 * radius + 1;
            }

            if (size > best_size) {
                int d = (size - 1) / 2;
                best_size = size;
                best_top = r - d;
                best_left = c - d;
                best_bottom = r + d;
                best_right = c + d;
            }
        }
    }

    if (top_out) *top_out = best_top;
    if (left_out) *left_out = best_left;
    if (bottom_out) *bottom_out = best_bottom;
    if (right_out) *right_out = best_right;

    return best_size;
}
