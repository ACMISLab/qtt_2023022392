/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1154
 * Dataset record id: teacher::codenet_28f6804f1b83b4fd_variant_b::grounded_direct_v1
 * sample_id: codenet_28f6804f1b83b4fd_variant_b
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
int count_hotspot_regions(const int *grid, int rows, int cols, int threshold,
                          int *parent, unsigned char *rank, int *window_sum)
{
    if (!grid || !parent || !rank || !window_sum || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        parent[i] = i;
        rank[i] = 0;
        window_sum[i] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum += grid[base + nc];
                }
            }
            window_sum[r * cols + c] = sum;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (window_sum[idx] < threshold) {
                continue;
            }

            if (c + 1 < cols) {
                int right = idx + 1;
                if (window_sum[right] >= threshold) {
                    int a = idx;
                    while (parent[a] != a) {
                        parent[a] = parent[parent[a]];
                        a = parent[a];
                    }
                    int b = right;
                    while (parent[b] != b) {
                        parent[b] = parent[parent[b]];
                        b = parent[b];
                    }
                    if (a != b) {
                        if (rank[a] < rank[b]) {
                            parent[a] = b;
                        } else if (rank[a] > rank[b]) {
                            parent[b] = a;
                        } else {
                            parent[b] = a;
                            rank[a] = (unsigned char)(rank[a] + 1);
                        }
                    }
                }
            }

            if (r + 1 < rows) {
                int down = idx + cols;
                if (window_sum[down] >= threshold) {
                    int a = idx;
                    while (parent[a] != a) {
                        parent[a] = parent[parent[a]];
                        a = parent[a];
                    }
                    int b = down;
                    while (parent[b] != b) {
                        parent[b] = parent[parent[b]];
                        b = parent[b];
                    }
                    if (a != b) {
                        if (rank[a] < rank[b]) {
                            parent[a] = b;
                        } else if (rank[a] > rank[b]) {
                            parent[b] = a;
                        } else {
                            parent[b] = a;
                            rank[a] = (unsigned char)(rank[a] + 1);
                        }
                    }
                }
            }
        }
    }

    for (int i = 0; i < total; ++i) {
        window_sum[i] = (window_sum[i] >= threshold) ? 1 : 0;
    }

    int components = 0;
    for (int i = 0; i < total; ++i) {
        if (window_sum[i] != 1) {
            continue;
        }
        int root = i;
        while (parent[root] != root) {
            parent[root] = parent[parent[root]];
            root = parent[root];
        }
        if (window_sum[root] == 1) {
            window_sum[root] = 2;
            ++components;
        }
    }

    return components;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_hotspot_regions(const int *grid, int rows, int cols, int threshold, int *parent, unsigned char *rank, int *window_sum)
{
    if (!grid || !parent || !rank || !window_sum || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vparent = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(parent + i), vparent, vl);
        __riscv_vse32_v_i32m1(window_sum + i, __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - i));
        __riscv_vse8_v_u8m1((uint8_t *)(rank + i), __riscv_vmv_v_x_u8m1(0, vl), vl);
        i += (int)vl;
    }

    if (rows > 2 && cols > 2) {
        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            int base_up = (r - 1) * cols;
            int base_mid = r * cols;
            int base_down = (r + 1) * cols;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t v;

                v = __riscv_vle32_v_i32m1(grid + base_up + c - 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                v = __riscv_vle32_v_i32m1(grid + base_up + c, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                v = __riscv_vle32_v_i32m1(grid + base_up + c + 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);

                v = __riscv_vle32_v_i32m1(grid + base_mid + c - 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                v = __riscv_vle32_v_i32m1(grid + base_mid + c, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                v = __riscv_vle32_v_i32m1(grid + base_mid + c + 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);

                v = __riscv_vle32_v_i32m1(grid + base_down + c - 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                v = __riscv_vle32_v_i32m1(grid + base_down + c, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                v = __riscv_vle32_v_i32m1(grid + base_down + c + 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v, vl);

                __riscv_vse32_v_i32m1(window_sum + base_mid + c, sum, vl);
                c += (int)vl;
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        int sum_top = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = dr;
            if (nr < 0 || nr >= rows) {
                continue;
            }
            int base = nr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                sum_top += grid[base + nc];
            }
        }
        window_sum[c] = sum_top;

        if (rows > 1) {
            int rb = rows - 1;
            int sum_bottom = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = rb + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum_bottom += grid[base + nc];
                }
            }
            window_sum[rb * cols + c] = sum_bottom;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int sum_left = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = r + dr;
            if (nr < 0 || nr >= rows) {
                continue;
            }
            int base = nr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = dc;
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                sum_left += grid[base + nc];
            }
        }
        window_sum[r * cols] = sum_left;

        if (cols > 1) {
            int cb = cols - 1;
            int sum_right = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = cb + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum_right += grid[base + nc];
                }
            }
            window_sum[r * cols + cb] = sum_right;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (window_sum[idx] < threshold) {
                continue;
            }

            if (c + 1 < cols) {
                int right = idx + 1;
                if (window_sum[right] >= threshold) {
                    int a = idx;
                    while (parent[a] != a) {
                        parent[a] = parent[parent[a]];
                        a = parent[a];
                    }
                    int b = right;
                    while (parent[b] != b) {
                        parent[b] = parent[parent[b]];
                        b = parent[b];
                    }
                    if (a != b) {
                        if (rank[a] < rank[b]) {
                            parent[a] = b;
                        } else if (rank[a] > rank[b]) {
                            parent[b] = a;
                        } else {
                            parent[b] = a;
                            rank[a] = (unsigned char)(rank[a] + 1);
                        }
                    }
                }
            }

            if (r + 1 < rows) {
                int down = idx + cols;
                if (window_sum[down] >= threshold) {
                    int a = idx;
                    while (parent[a] != a) {
                        parent[a] = parent[parent[a]];
                        a = parent[a];
                    }
                    int b = down;
                    while (parent[b] != b) {
                        parent[b] = parent[parent[b]];
                        b = parent[b];
                    }
                    if (a != b) {
                        if (rank[a] < rank[b]) {
                            parent[a] = b;
                        } else if (rank[a] > rank[b]) {
                            parent[b] = a;
                        } else {
                            parent[b] = a;
                            rank[a] = (unsigned char)(rank[a] + 1);
                        }
                    }
                }
            }
        }
    }

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vws = __riscv_vle32_v_i32m1(window_sum + i, vl);
        vbool32_t keep = __riscv_vmsge_vx_i32m1_b32(vws, threshold, vl);
        __riscv_vse32_v_i32m1(window_sum + i,
                              __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, keep, vl),
                              vl);
        i += (int)vl;
    }

    int components = 0;
    for (int i = 0; i < total; ++i) {
        if (window_sum[i] != 1) {
            continue;
        }
        int root = i;
        while (parent[root] != root) {
            parent[root] = parent[parent[root]];
            root = parent[root];
        }
        if (window_sum[root] == 1) {
            window_sum[root] = 2;
            ++components;
        }
    }

    return components;
}
