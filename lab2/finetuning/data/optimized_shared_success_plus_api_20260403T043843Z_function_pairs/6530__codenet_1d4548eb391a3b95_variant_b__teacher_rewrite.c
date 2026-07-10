/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6530
 * Dataset record id: teacher::codenet_1d4548eb391a3b95_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1d4548eb391a3b95_variant_b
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
int initialize_blocked_grid_metadata(const int *grid, int rows, int cols, int block_rows, int block_cols, int *parent, int *depth, int *set_size, int *neighbor_sum) {
    if (!grid || !parent || !depth || !set_size || !neighbor_sum) {
        return -1;
    }
    if (rows <= 0 || cols <= 0) {
        return -1;
    }
    if (block_rows <= 0) {
        block_rows = 8;
    }
    if (block_cols <= 0) {
        block_cols = 8;
    }

    int active_count = 0;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;

                for (int c = bc; c < c_end; ++c) {
                    int idx = row_base + c;
                    int cell = *(grid + idx);

                    parent[idx] = idx;
                    depth[idx] = 0;
                    set_size[idx] = (cell != 0) ? 1 : 0;
                    active_count += set_size[idx];

                    int acc = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        int nrow_base = nr * cols;

                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            if (nr == r && nc == c) {
                                continue;
                            }
                            acc += *(grid + nrow_base + nc);
                        }
                    }

                    neighbor_sum[idx] = acc;
                }
            }
        }
    }

    return active_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int initialize_blocked_grid_metadata(const int *grid, int rows, int cols, int block_rows, int block_cols, int *parent, int *depth,
                                     int *set_size, int *neighbor_sum)
{
    if (!grid || !parent || !depth || !set_size || !neighbor_sum) {
        return -1;
    }
    if (rows <= 0 || cols <= 0) {
        return -1;
    }
    if (block_rows <= 0) {
        block_rows = 8;
    }
    if (block_cols <= 0) {
        block_cols = 8;
    }

    const size_t total_elems = (size_t)rows * (size_t)cols;

    size_t vl = __riscv_vsetvl_e32m1(total_elems);
    vuint32m1_t v_active = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t v_lane = __riscv_vid_v_u32m1(vl);
    vint32m1_t v_zero_i32 = __riscv_vmv_v_x_i32m1(0, vl);

    size_t idx = 0;
    for (; idx + vl <= total_elems; idx += vl) {
        vint32m1_t v_grid = __riscv_vle32_v_i32m1((const int32_t *)(grid + idx), vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v_grid, 0, vl);

        v_active = __riscv_vadd_vx_u32m1_m(m_nz, v_active, 1u, vl);

        vuint32m1_t v_idx = __riscv_vadd_vx_u32m1(v_lane, (uint32_t)idx, vl);
        vint32m1_t v_idx_i32 = __riscv_vreinterpret_v_u32m1_i32m1(v_idx);
        __riscv_vse32_v_i32m1((int32_t *)(parent + idx), v_idx_i32, vl);
        __riscv_vse32_v_i32m1((int32_t *)(depth + idx), v_zero_i32, vl);

        vint32m1_t v_set = __riscv_vmv_v_x_i32m1(0, vl);
        v_set = __riscv_vadd_vx_i32m1_m(m_nz, v_set, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(set_size + idx), v_set, vl);
    }

    int active_tail = 0;
    for (; idx < total_elems; ++idx) {
        int cell = grid[idx];
        int sz = (cell != 0) ? 1 : 0;
        parent[idx] = (int)idx;
        depth[idx] = 0;
        set_size[idx] = sz;
        active_tail += sz;
    }

    vuint32m1_t v_zero_u32 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t v_red = __riscv_vredsum_vs_u32m1_u32m1(v_active, v_zero_u32, vl);
    int active_count = (int)__riscv_vmv_x_s_u32m1_u32(v_red) + active_tail;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int nr = r - 1; nr <= r + 1; ++nr) {
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int nrow_base = nr * cols;
                    for (int nc = c - 1; nc <= c + 1; ++nc) {
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        if (nr == r && nc == c) {
                            continue;
                        }
                        acc += grid[nrow_base + nc];
                    }
                }
                neighbor_sum[row_base + c] = acc;
            }
        }
        return active_count;
    }

    for (int c = 0; c < cols; ++c) {
        int acc0 = 0;
        int acc1 = 0;
        for (int nr = -1; nr <= 1; ++nr) {
            int r0 = nr;
            int r1 = rows - 1 + nr;
            if (r0 >= 0 && r0 < rows) {
                int base0 = r0 * cols;
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if (nc < 0 || nc >= cols) continue;
                    if (r0 == 0 && nc == c) continue;
                    acc0 += grid[base0 + nc];
                }
            }
            if (r1 >= 0 && r1 < rows) {
                int base1 = r1 * cols;
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if (nc < 0 || nc >= cols) continue;
                    if (r1 == rows - 1 && nc == c) continue;
                    acc1 += grid[base1 + nc];
                }
            }
        }
        neighbor_sum[c] = acc0;
        neighbor_sum[(rows - 1) * cols + c] = acc1;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;

        for (int c = 0; c < cols; c += (cols - 1)) {
            int acc = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                int base = nr * cols;
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if (nc < 0 || nc >= cols) continue;
                    if (nr == r && nc == c) continue;
                    acc += grid[base + nc];
                }
            }
            neighbor_sum[row_base + c] = acc;
        }

        const int *up = grid + (r - 1) * cols;
        const int *mid = grid + row_base;
        const int *down = grid + (r + 1) * cols;

        int c = 1;
        const int end = cols - 1;
        while (c < end) {
            size_t vl2 = __riscv_vsetvl_e32m1((size_t)(end - c));

            vint32m1_t sum = __riscv_vle32_v_i32m1((const int32_t *)(up + c - 1), vl2);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(up + c), vl2), vl2);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(up + c + 1), vl2), vl2);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl2), vl2);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl2), vl2);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(down + c - 1), vl2), vl2);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(down + c), vl2), vl2);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1((const int32_t *)(down + c + 1), vl2), vl2);

            __riscv_vse32_v_i32m1((int32_t *)(neighbor_sum + row_base + c), sum, vl2);
            c += (int)vl2;
        }
    }

    return active_count;
}
