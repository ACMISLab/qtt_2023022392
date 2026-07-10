/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3000
 * Dataset record id: teacher::codenet_6f624da5ac09a072_variant_b::grounded_direct_v1
 * sample_id: codenet_6f624da5ac09a072_variant_b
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
void analyze_matrix_tiles(
    const int *matrix,
    int rows,
    int cols,
    int tile_h,
    int tile_w,
    int *depth,
    int *maxElement,
    int *minElement,
    int *setSize)
{
    if (!matrix || !depth || !maxElement || !minElement || !setSize) {
        return;
    }
    if (rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    int tile_rows = (rows + tile_h - 1) / tile_h;
    int tile_cols = (cols + tile_w - 1) / tile_w;
    int tile_count = tile_rows * tile_cols;

    for (int i = 0; i < tile_count; ++i) {
        depth[i] = 0;
        maxElement[i] = -1;
        minElement[i] = -1;
        setSize[i] = 0;
    }

    for (int tr = 0; tr < tile_rows; ++tr) {
        int r0 = tr * tile_h;
        int r1 = r0 + tile_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int tc = 0; tc < tile_cols; ++tc) {
            int c0 = tc * tile_w;
            int c1 = c0 + tile_w;
            if (c1 > cols) {
                c1 = cols;
            }

            int tile_id = tr * tile_cols + tc;
            int first = 1;
            int max_val = 0;
            int min_val = 0;
            int local_depth = 0;
            int local_size = 0;

            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * cols;
                for (int c = c0; c < c1; ++c) {
                    int flat_idx = r * cols + c;
                    int v = row_ptr[c];

                    if (first) {
                        max_val = v;
                        min_val = v;
                        maxElement[tile_id] = flat_idx;
                        minElement[tile_id] = flat_idx;
                        first = 0;
                    } else {
                        if (v > max_val) {
                            max_val = v;
                            maxElement[tile_id] = flat_idx;
                        }
                        if (v < min_val) {
                            min_val = v;
                            minElement[tile_id] = flat_idx;
                        }
                    }

                    int neighbor_sum = v;
                    if (r > 0) {
                        neighbor_sum += matrix[(r - 1) * cols + c];
                    }
                    if (r + 1 < rows) {
                        neighbor_sum += matrix[(r + 1) * cols + c];
                    }
                    if (c > 0) {
                        neighbor_sum += row_ptr[c - 1];
                    }
                    if (c + 1 < cols) {
                        neighbor_sum += row_ptr[c + 1];
                    }
                    if (neighbor_sum > 3 * v) {
                        local_size++;
                    }

                    if (r > r0 && c > c0) {
                        int up = matrix[(r - 1) * cols + c];
                        int left = row_ptr[c - 1];
                        int diag = matrix[(r - 1) * cols + (c - 1)];
                        if (v >= up && v >= left && v >= diag) {
                            local_depth++;
                        }
                    }
                }
            }

            depth[tile_id] = local_depth;
            setSize[tile_id] = local_size;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void analyze_matrix_tiles(const int *matrix, int rows, int cols, int tile_h, int tile_w, int *depth, int *maxElement, int *minElement, int *setSize)
{
    if (!matrix || !depth || !maxElement || !minElement || !setSize) {
        return;
    }
    if (rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    int tile_rows = (rows + tile_h - 1) / tile_h;
    int tile_cols = (cols + tile_w - 1) / tile_w;
    int tile_count = tile_rows * tile_cols;

    for (int i = 0; i < tile_count; ++i) {
        depth[i] = 0;
        maxElement[i] = -1;
        minElement[i] = -1;
        setSize[i] = 0;
    }

    for (int tr = 0; tr < tile_rows; ++tr) {
        int r0 = tr * tile_h;
        int r1 = r0 + tile_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int tc = 0; tc < tile_cols; ++tc) {
            int c0 = tc * tile_w;
            int c1 = c0 + tile_w;
            if (c1 > cols) {
                c1 = cols;
            }

            int tile_id = tr * tile_cols + tc;
            int local_depth = 0;
            int local_size = 0;

            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * cols;
                if (c0 == 0 && c0 < c1) {
                    int v = row_ptr[0];
                    int neighbor_sum = v;
                    if (r > 0) {
                        neighbor_sum += matrix[(r - 1) * cols + 0];
                    }
                    if (r + 1 < rows) {
                        neighbor_sum += matrix[(r + 1) * cols + 0];
                    }
                    if (cols > 1) {
                        neighbor_sum += row_ptr[1];
                    }
                    if (neighbor_sum > 3 * v) {
                        local_size++;
                    }
                }

                if (c1 == cols && cols > 1 && (cols - 1) != 0 && (cols - 1) >= c0) {
                    int cc = cols - 1;
                    int v = row_ptr[cc];
                    int neighbor_sum = v;
                    if (r > 0) {
                        neighbor_sum += matrix[(r - 1) * cols + cc];
                    }
                    if (r + 1 < rows) {
                        neighbor_sum += matrix[(r + 1) * cols + cc];
                    }
                    neighbor_sum += row_ptr[cc - 1];
                    if (neighbor_sum > 3 * v) {
                        local_size++;
                    }
                }

                int c_start = c0;
                if (c_start < 1) {
                    c_start = 1;
                }
                int c_end = c1;
                if (c_end > cols - 1) {
                    c_end = cols - 1;
                }

                int c = c_start;
                while (c < c_end) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(c_end - c));
                    vint32m1_t v_cur = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    vint32m1_t v_sum = v_cur;

                    if (r > 0) {
                        vint32m1_t v_up = __riscv_vle32_v_i32m1(matrix + (r - 1) * cols + c, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up, vl);
                    }
                    if (r + 1 < rows) {
                        vint32m1_t v_down = __riscv_vle32_v_i32m1(matrix + (r + 1) * cols + c, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
                    }

                    vint32m1_t v_left_nb = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
                    vint32m1_t v_right_nb = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left_nb, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right_nb, vl);

                    vint32m1_t v_thr = __riscv_vmul_vx_i32m1(v_cur, 3, vl);
                    vbool32_t m_gt = __riscv_vmslt_vv_i32m1_b32(v_thr, v_sum, vl);
                    local_size += (int)__riscv_vcpop_m_b32(m_gt, vl);

                    c += (int)vl;
                }

                if (r > r0) {
                    int d_start = c0 + 1;
                    if (d_start < 1) {
                        d_start = 1;
                    }
                    int d_end = c1;

                    int dc = d_start;
                    while (dc < d_end) {
                        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(d_end - dc));
                        vint32m1_t v_cur = __riscv_vle32_v_i32m1(row_ptr + dc, vl);
                        vint32m1_t v_up = __riscv_vle32_v_i32m1(matrix + (r - 1) * cols + dc, vl);
                        vint32m1_t v_left = __riscv_vle32_v_i32m1(row_ptr + dc - 1, vl);
                        vint32m1_t v_diag = __riscv_vle32_v_i32m1(matrix + (r - 1) * cols + (dc - 1), vl);

                        vbool32_t m_up = __riscv_vmsle_vv_i32m1_b32(v_up, v_cur, vl);
                        vbool32_t m_left = __riscv_vmsle_vv_i32m1_b32(v_left, v_cur, vl);
                        vbool32_t m_diag = __riscv_vmsle_vv_i32m1_b32(v_diag, v_cur, vl);
                        vbool32_t m_all = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(m_up, m_left, vl), m_diag, vl);
                        local_depth += (int)__riscv_vcpop_m_b32(m_all, vl);

                        dc += (int)vl;
                    }
                }
            }

            int first = 1;
            int max_val = 0;
            int min_val = 0;
            int max_idx = -1;
            int min_idx = -1;
            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * cols;
                for (int c = c0; c < c1; ++c) {
                    int flat_idx = r * cols + c;
                    int v = row_ptr[c];

                    if (first) {
                        max_val = v;
                        min_val = v;
                        max_idx = flat_idx;
                        min_idx = flat_idx;
                        first = 0;
                    } else {
                        if (v > max_val) {
                            max_val = v;
                            max_idx = flat_idx;
                        }
                        if (v < min_val) {
                            min_val = v;
                            min_idx = flat_idx;
                        }
                    }
                }
            }

            maxElement[tile_id] = max_idx;
            minElement[tile_id] = min_idx;
            depth[tile_id] = local_depth;
            setSize[tile_id] = local_size;
        }
    }
}
