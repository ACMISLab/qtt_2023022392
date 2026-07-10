/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3588
 * Dataset record id: teacher::codenet_898ce016ab3980b7_variant_b::grounded_direct_v1
 * sample_id: codenet_898ce016ab3980b7_variant_b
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
int analyze_grid_links(const int *grid, int rows, int cols,
                       int *parent, unsigned char *rankv,
                       int *neighbor_sum, int redundant_pair[2]) {
    if (grid == 0 || parent == 0 || rankv == 0 || neighbor_sum == 0 || redundant_pair == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int cell_count = rows * cols;
    for (int i = 0; i < cell_count; ++i) {
        parent[i] = i;
        rankv[i] = 0;
        neighbor_sum[i] = 0;
    }

    redundant_pair[0] = -1;
    redundant_pair[1] = -1;
    int redundant_edges = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int row_base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum += grid[row_base + nc];
                }
            }
            neighbor_sum[r * cols + c] = sum;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (grid[idx] == 0) {
                continue;
            }

            for (int d = 0; d < 2; ++d) {
                int nr = r + (d == 1);
                int nc = c + (d == 0);
                if (nr >= rows || nc >= cols) {
                    continue;
                }

                int nidx = nr * cols + nc;
                if (grid[nidx] == 0) {
                    continue;
                }

                int root_a = idx;
                while (parent[root_a] != root_a) {
                    root_a = parent[root_a];
                }
                int walk = idx;
                while (parent[walk] != walk) {
                    int next = parent[walk];
                    parent[walk] = root_a;
                    walk = next;
                }

                int root_b = nidx;
                while (parent[root_b] != root_b) {
                    root_b = parent[root_b];
                }
                walk = nidx;
                while (parent[walk] != walk) {
                    int next = parent[walk];
                    parent[walk] = root_b;
                    walk = next;
                }

                if (root_a == root_b) {
                    ++redundant_edges;
                    if (redundant_pair[0] < 0) {
                        redundant_pair[0] = idx;
                        redundant_pair[1] = nidx;
                    }
                    continue;
                }

                if (rankv[root_a] < rankv[root_b]) {
                    parent[root_a] = root_b;
                } else if (rankv[root_a] > rankv[root_b]) {
                    parent[root_b] = root_a;
                } else {
                    parent[root_b] = root_a;
                    rankv[root_a] = (unsigned char)(rankv[root_a] + 1);
                }
            }
        }
    }

    return redundant_edges;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_grid_links(const int *grid, int rows, int cols, int *parent, unsigned char *rankv, int *neighbor_sum, int redundant_pair[2])
{
    if (grid == 0 || parent == 0 || rankv == 0 || neighbor_sum == 0 || redundant_pair == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int cell_count = rows * cols;
    for (int i = 0; i < cell_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cell_count - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (unsigned)i, vl);
        __riscv_vse32_v_u32m1((unsigned int *)(parent + i), vindex, vl);

        vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(rankv + i, vzero8, vl);

        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(neighbor_sum + i, vzero32, vl);

        i += (int)vl;
    }

    redundant_pair[0] = -1;
    redundant_pair[1] = -1;
    int redundant_edges = 0;

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;
        if (rows >= 3 && cols >= 3 && r > 0 && r < rows - 1) {
            {
                int c = 0;
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    int row_base = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        sum += grid[row_base + nc];
                    }
                }
                neighbor_sum[row_off + c] = sum;
            }

            const int *row_m1 = grid + (r - 1) * cols;
            const int *row_0 = grid + r * cols;
            const int *row_p1 = grid + (r + 1) * cols;

            int c = 1;
            int remaining = cols - 2;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t s = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c - 1), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c + 1), vl), vl);

                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c - 1), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c + 1), vl), vl);

                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c - 1), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c + 1), vl), vl);

                __riscv_vse32_v_i32m1((int32_t *)(neighbor_sum + row_off + c), s, vl);

                c += (int)vl;
                remaining -= (int)vl;
            }

            {
                int c_right = cols - 1;
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    int row_base = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c_right + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        sum += grid[row_base + nc];
                    }
                }
                neighbor_sum[row_off + c_right] = sum;
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int row_base = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        sum += grid[row_base + nc];
                    }
                }
                neighbor_sum[row_off + c] = sum;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (grid[idx] == 0) {
                continue;
            }

            for (int d = 0; d < 2; ++d) {
                int nr = r + (d == 1);
                int nc = c + (d == 0);
                if (nr >= rows || nc >= cols) {
                    continue;
                }

                int nidx = nr * cols + nc;
                if (grid[nidx] == 0) {
                    continue;
                }

                int root_a = idx;
                while (parent[root_a] != root_a) {
                    root_a = parent[root_a];
                }
                int walk = idx;
                while (parent[walk] != walk) {
                    int next = parent[walk];
                    parent[walk] = root_a;
                    walk = next;
                }

                int root_b = nidx;
                while (parent[root_b] != root_b) {
                    root_b = parent[root_b];
                }
                walk = nidx;
                while (parent[walk] != walk) {
                    int next = parent[walk];
                    parent[walk] = root_b;
                    walk = next;
                }

                if (root_a == root_b) {
                    ++redundant_edges;
                    if (redundant_pair[0] < 0) {
                        redundant_pair[0] = idx;
                        redundant_pair[1] = nidx;
                    }
                    continue;
                }

                if (rankv[root_a] < rankv[root_b]) {
                    parent[root_a] = root_b;
                } else if (rankv[root_a] > rankv[root_b]) {
                    parent[root_b] = root_a;
                } else {
                    parent[root_b] = root_a;
                    rankv[root_a] = (unsigned char)(rankv[root_a] + 1);
                }
            }
        }
    }

    return redundant_edges;
}
