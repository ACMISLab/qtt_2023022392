/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5280
 * Dataset record id: teacher::codenet_d1b8f3d1e2d06865_variant_b::grounded_direct_v1
 * sample_id: codenet_d1b8f3d1e2d06865_variant_b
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
int count_axis_symmetric_spans(const int *grid, int rows, int cols, int max_radius)
{
    if (grid == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int k = 0;
            while (c - k >= 0 && c + k < cols && (max_radius <= 0 || k <= max_radius)) {
                if (grid[r * cols + (c - k)] != grid[r * cols + (c + k)]) {
                    break;
                }
                total++;
                k++;
            }

            k = 0;
            while (c - k >= 0 && c + 1 + k < cols && (max_radius <= 0 || k <= max_radius)) {
                if (grid[r * cols + (c - k)] != grid[r * cols + (c + 1 + k)]) {
                    break;
                }
                total++;
                k++;
            }

            k = 0;
            while (r - k >= 0 && r + k < rows && (max_radius <= 0 || k <= max_radius)) {
                if (grid[(r - k) * cols + c] != grid[(r + k) * cols + c]) {
                    break;
                }
                total++;
                k++;
            }

            k = 0;
            while (r - k >= 0 && r + 1 + k < rows && (max_radius <= 0 || k <= max_radius)) {
                if (grid[(r - k) * cols + c] != grid[(r + 1 + k) * cols + c]) {
                    break;
                }
                total++;
                k++;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_axis_symmetric_spans(const int *grid, int rows, int cols, int max_radius)
{
    if (grid == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    const int use_radius_limit = (max_radius > 0) ? 1 : 0;
    int total = 0;

    for (int r = 0; r < rows; ++r) {
        const int32_t *row = (const int32_t *)(grid + (ptrdiff_t)r * cols);
        for (int c = 0; c < cols; ++c) {
            int limit = c;
            int right_room = cols - 1 - c;
            if (right_room < limit) {
                limit = right_room;
            }
            if (use_radius_limit && limit > max_radius) {
                limit = max_radius;
            }

            int k = 0;
            while (k <= limit) {
                int remaining = limit - k + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                const int32_t *left_base = row + (c - k);
                const int32_t *right_base = row + (c + k);

                vint32m1_t v_left = __riscv_vlse32_v_i32m1(left_base, -(ptrdiff_t)sizeof(int32_t), vl);
                vint32m1_t v_right = __riscv_vle32_v_i32m1(right_base, vl);
                vbool32_t v_mis = __riscv_vmsne_vv_i32m1_b32(v_left, v_right, vl);
                long first = __riscv_vfirst_m_b32(v_mis, vl);
                if (first < 0) {
                    total += (int)vl;
                    k += (int)vl;
                } else {
                    total += (int)first;
                    break;
                }
            }

            limit = c;
            right_room = cols - 2 - c;
            if (right_room < limit) {
                limit = right_room;
            }
            if (use_radius_limit && limit > max_radius) {
                limit = max_radius;
            }

            if (limit >= 0) {
                k = 0;
                while (k <= limit) {
                    int remaining = limit - k + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    const int32_t *left_base = row + (c - k);
                    const int32_t *right_base = row + (c + 1 + k);

                    vint32m1_t v_left = __riscv_vlse32_v_i32m1(left_base, -(ptrdiff_t)sizeof(int32_t), vl);
                    vint32m1_t v_right = __riscv_vle32_v_i32m1(right_base, vl);
                    vbool32_t v_mis = __riscv_vmsne_vv_i32m1_b32(v_left, v_right, vl);
                    long first = __riscv_vfirst_m_b32(v_mis, vl);
                    if (first < 0) {
                        total += (int)vl;
                        k += (int)vl;
                    } else {
                        total += (int)first;
                        break;
                    }
                }
            }
        }
    }

    const ptrdiff_t row_stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
    for (int c = 0; c < cols; ++c) {
        const int32_t *col0 = (const int32_t *)(grid + c);
        for (int r = 0; r < rows; ++r) {
            int limit = r;
            int down_room = rows - 1 - r;
            if (down_room < limit) {
                limit = down_room;
            }
            if (use_radius_limit && limit > max_radius) {
                limit = max_radius;
            }

            int k = 0;
            while (k <= limit) {
                int remaining = limit - k + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                const int32_t *up_base = col0 + (ptrdiff_t)(r - k) * cols;
                const int32_t *down_base = col0 + (ptrdiff_t)(r + k) * cols;

                vint32m1_t v_up = __riscv_vlse32_v_i32m1(up_base, -row_stride_bytes, vl);
                vint32m1_t v_down = __riscv_vlse32_v_i32m1(down_base, row_stride_bytes, vl);
                vbool32_t v_mis = __riscv_vmsne_vv_i32m1_b32(v_up, v_down, vl);
                long first = __riscv_vfirst_m_b32(v_mis, vl);
                if (first < 0) {
                    total += (int)vl;
                    k += (int)vl;
                } else {
                    total += (int)first;
                    break;
                }
            }

            limit = r;
            down_room = rows - 2 - r;
            if (down_room < limit) {
                limit = down_room;
            }
            if (use_radius_limit && limit > max_radius) {
                limit = max_radius;
            }

            if (limit >= 0) {
                k = 0;
                while (k <= limit) {
                    int remaining = limit - k + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    const int32_t *up_base = col0 + (ptrdiff_t)(r - k) * cols;
                    const int32_t *down_base = col0 + (ptrdiff_t)(r + 1 + k) * cols;

                    vint32m1_t v_up = __riscv_vlse32_v_i32m1(up_base, -row_stride_bytes, vl);
                    vint32m1_t v_down = __riscv_vlse32_v_i32m1(down_base, row_stride_bytes, vl);
                    vbool32_t v_mis = __riscv_vmsne_vv_i32m1_b32(v_up, v_down, vl);
                    long first = __riscv_vfirst_m_b32(v_mis, vl);
                    if (first < 0) {
                        total += (int)vl;
                        k += (int)vl;
                    } else {
                        total += (int)first;
                        break;
                    }
                }
            }
        }
    }

    return total;
}
