/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7102
 * Dataset record id: teacher::codenet_cecbb9e3cefc6291_variant_b::grounded_direct_v1
 * sample_id: codenet_cecbb9e3cefc6291_variant_b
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
int pick_best_block_with_neighbors(const int *matrix, int rows, int cols,
                                   int block_h, int block_w, int min_score,
                                   int *active_mask) {
    int i, j, r, c;
    int best_top = -1;
    int best_left = -1;
    int best_score = 0;
    int found = 0;

    if (!matrix || !active_mask || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }
    if (block_h > rows || block_w > cols) {
        return -1;
    }

    for (i = 0; i < rows * cols; ++i) {
        active_mask[i] = 0;
    }

    for (i = 0; i <= rows - block_h; ++i) {
        for (j = 0; j <= cols - block_w; ++j) {
            int score = 0;

            for (r = 0; r < block_h; ++r) {
                int row = i + r;
                int base = row * cols + j;

                for (c = 0; c < block_w; ++c) {
                    int col = j + c;
                    int idx = base + c;
                    int center = matrix[idx];
                    int neighbor_sum = 0;

                    if (row > 0) neighbor_sum += matrix[idx - cols];
                    if (row + 1 < rows) neighbor_sum += matrix[idx + cols];
                    if (col > 0) neighbor_sum += matrix[idx - 1];
                    if (col + 1 < cols) neighbor_sum += matrix[idx + 1];

                    score += center * 4 - neighbor_sum;
                    active_mask[idx] = 1;
                }
            }

            if (score >= min_score && (!found || score > best_score)) {
                if (found) {
                    for (r = 0; r < block_h; ++r) {
                        int old_base = (best_top + r) * cols + best_left;
                        for (c = 0; c < block_w; ++c) {
                            active_mask[old_base + c] = 0;
                        }
                    }
                }

                for (r = 0; r < block_h; ++r) {
                    int new_base = (i + r) * cols + j;
                    for (c = 0; c < block_w; ++c) {
                        active_mask[new_base + c] = 1;
                    }
                }

                best_score = score;
                best_top = i;
                best_left = j;
                found = 1;
            } else {
                for (r = 0; r < block_h; ++r) {
                    int clear_base = (i + r) * cols + j;
                    for (c = 0; c < block_w; ++c) {
                        active_mask[clear_base + c] = 0;
                    }
                }
            }
        }
    }

    if (!found) {
        return -1;
    }
    return best_top * cols + best_left;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pick_best_block_with_neighbors(const int *matrix, int rows, int cols, int block_h, int block_w, int min_score, int *active_mask)
{
    if (!matrix || !active_mask || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }
    if (block_h > rows || block_w > cols) {
        return -1;
    }

    const int total = rows * cols;
    for (int idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(active_mask + idx, vzero, vl);
        idx += (int)vl;
    }

    int best_top = -1;
    int best_left = -1;
    int best_score = 0;
    int found = 0;

    const size_t vlc = __riscv_vsetvl_e32m1(8);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlc);

    for (int i = 0; i <= rows - block_h; ++i) {
        for (int j = 0; j <= cols - block_w; ++j) {
            int score = 0;

            const int col_first = j;
            const int col_last = j + block_w - 1;

            for (int r = 0; r < block_h; ++r) {
                const int row = i + r;
                const int base = row * cols;

                if (col_first == 0) {
                    const int idx0 = base;
                    int neighbor_sum = 0;
                    if (row > 0) neighbor_sum += matrix[idx0 - cols];
                    if (row + 1 < rows) neighbor_sum += matrix[idx0 + cols];
                    if (cols > 1) neighbor_sum += matrix[idx0 + 1];
                    score += matrix[idx0] * 4 - neighbor_sum;
                }

                if (col_last == cols - 1 && col_last != 0) {
                    const int idx1 = base + (cols - 1);
                    int neighbor_sum = 0;
                    if (row > 0) neighbor_sum += matrix[idx1 - cols];
                    if (row + 1 < rows) neighbor_sum += matrix[idx1 + cols];
                    neighbor_sum += matrix[idx1 - 1];
                    score += matrix[idx1] * 4 - neighbor_sum;
                }

                int interior_start = col_first;
                if (interior_start < 1) interior_start = 1;
                int interior_end = col_last;
                if (interior_end > cols - 2) interior_end = cols - 2;

                if (interior_start <= interior_end) {
                    const int end_excl = interior_end + 1;
                    int c = interior_start;

                    vint32m1_t vacc = vzero32;
                    for (; c + (int)vlc <= end_excl; c += (int)vlc) {
                        const int idx = base + c;
                        const vint32m1_t vcenter = __riscv_vle32_v_i32m1(matrix + idx, vlc);
                        const vint32m1_t vleft = __riscv_vle32_v_i32m1(matrix + idx - 1, vlc);
                        const vint32m1_t vright = __riscv_vle32_v_i32m1(matrix + idx + 1, vlc);

                        vint32m1_t vneighbor = __riscv_vadd_vv_i32m1(vleft, vright, vlc);
                        if (row > 0) {
                            vint32m1_t vup = __riscv_vle32_v_i32m1(matrix + idx - cols, vlc);
                            vneighbor = __riscv_vadd_vv_i32m1(vneighbor, vup, vlc);
                        }
                        if (row + 1 < rows) {
                            vint32m1_t vdown = __riscv_vle32_v_i32m1(matrix + idx + cols, vlc);
                            vneighbor = __riscv_vadd_vv_i32m1(vneighbor, vdown, vlc);
                        }

                        const vint32m1_t vcenter4 = __riscv_vmul_vx_i32m1(vcenter, 4, vlc);
                        const vint32m1_t vcontrib = __riscv_vsub_vv_i32m1(vcenter4, vneighbor, vlc);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlc);
                    }

                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero32, vlc);
                    int chunk_sum = 0;
                    __riscv_vse32_v_i32m1(&chunk_sum, vred, 1);
                    score += chunk_sum;

                    for (; c < end_excl; ++c) {
                        const int idx = base + c;
                        int neighbor_sum = matrix[idx - 1] + matrix[idx + 1];
                        if (row > 0) neighbor_sum += matrix[idx - cols];
                        if (row + 1 < rows) neighbor_sum += matrix[idx + cols];
                        score += matrix[idx] * 4 - neighbor_sum;
                    }
                }
            }

            if (score >= min_score && (!found || score > best_score)) {
                best_score = score;
                best_top = i;
                best_left = j;
                found = 1;
            }
        }
    }

    if (!found) {
        return -1;
    }

    for (int r = 0; r < block_h; ++r) {
        const int base = (best_top + r) * cols + best_left;
        for (int c = 0; c < block_w;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c));
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(active_mask + base + c, vone, vl);
            c += (int)vl;
        }
    }

    return best_top * cols + best_left;
}
