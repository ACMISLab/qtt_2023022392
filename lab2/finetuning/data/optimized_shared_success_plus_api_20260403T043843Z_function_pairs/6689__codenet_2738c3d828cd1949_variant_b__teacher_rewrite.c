/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6689
 * Dataset record id: teacher::codenet_2738c3d828cd1949_variant_b::grounded_direct_v1
 * sample_id: codenet_2738c3d828cd1949_variant_b
 * split: val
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
void build_grid_parent_lift(const int *grid, int rows, int cols, int maxlift, int *neigh_avg, int *depth, int *lift) {
    if (!grid || !neigh_avg || !depth || !lift || rows <= 0 || cols <= 0 || maxlift <= 0) {
        return;
    }

    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        depth[idx] = 0;
        int base = idx * maxlift;
        for (int k = 0; k < maxlift; ++k) {
            lift[base + k] = -1;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int cnt = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int row_off = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum += grid[row_off + nc];
                    ++cnt;
                }
            }
            neigh_avg[r * cols + c] = (cnt > 0) ? (sum / cnt) : 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int current = neigh_avg[idx];
            int parent = -1;
            int best_drop = 2147483647;

            if (r > 0) {
                int cand = (r - 1) * cols + c;
                int drop = current - neigh_avg[cand];
                if (drop > 0 && drop < best_drop) {
                    best_drop = drop;
                    parent = cand;
                }
            }
            if (c > 0) {
                int cand = r * cols + (c - 1);
                int drop = current - neigh_avg[cand];
                if (drop > 0 && drop < best_drop) {
                    best_drop = drop;
                    parent = cand;
                }
            }
            if (r > 0 && c > 0) {
                int cand = (r - 1) * cols + (c - 1);
                int drop = current - neigh_avg[cand];
                if (drop > 0 && drop < best_drop) {
                    best_drop = drop;
                    parent = cand;
                }
            }

            int jump_base = idx * maxlift;
            lift[jump_base] = parent;
            if (parent >= 0) {
                depth[idx] = depth[parent] + 1;
            }

            for (int k = 1; k < maxlift; ++k) {
                int prev = lift[jump_base + k - 1];
                if (prev >= 0) {
                    lift[jump_base + k] = lift[prev * maxlift + (k - 1)];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_grid_parent_lift(const int *grid, int rows, int cols, int maxlift, int *neigh_avg, int *depth, int *lift)
{
    if (!grid || !neigh_avg || !depth || !lift || rows <= 0 || cols <= 0 || maxlift <= 0) {
        return;
    }

    int total = rows * cols;

    {
        size_t remaining = (size_t)total;
        int *out = depth;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)out, vzero, vl);
            out += (int)vl;
            remaining -= vl;
        }
    }

    {
        size_t remaining = (size_t)total * (size_t)maxlift;
        int *out = lift;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1((int32_t *)out, vneg1, vl);
            out += (int)vl;
            remaining -= vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols;) {
            if (r > 0 && r + 1 < rows && c > 0 && c + 1 < cols) {
                int c0 = c;
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c0));

                const int *row_up = grid + (r - 1) * cols;
                const int *row_mid = grid + row_base;
                const int *row_dn = grid + (r + 1) * cols;

                vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t v;

                v = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c0 - 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
                v = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c0), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
                v = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c0 + 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);

                v = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c0 - 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
                v = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c0), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
                v = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c0 + 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);

                v = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c0 - 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
                v = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c0), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
                v = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c0 + 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);

                vint32m1_t avgv = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
                __riscv_vse32_v_i32m1((int32_t *)(neigh_avg + row_base + c0), avgv, vl);

                c += (int)vl;
            } else {
                int sum = 0;
                int cnt = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int row_off = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        sum += grid[row_off + nc];
                        ++cnt;
                    }
                }
                neigh_avg[row_base + c] = (cnt > 0) ? (sum / cnt) : 0;
                ++c;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int current = neigh_avg[idx];
            int parent = -1;
            int best_drop = 2147483647;

            if (r > 0) {
                int cand = (r - 1) * cols + c;
                int drop = current - neigh_avg[cand];
                if (drop > 0 && drop < best_drop) {
                    best_drop = drop;
                    parent = cand;
                }
            }
            if (c > 0) {
                int cand = r * cols + (c - 1);
                int drop = current - neigh_avg[cand];
                if (drop > 0 && drop < best_drop) {
                    best_drop = drop;
                    parent = cand;
                }
            }
            if (r > 0 && c > 0) {
                int cand = (r - 1) * cols + (c - 1);
                int drop = current - neigh_avg[cand];
                if (drop > 0 && drop < best_drop) {
                    best_drop = drop;
                    parent = cand;
                }
            }

            int jump_base = idx * maxlift;
            lift[jump_base] = parent;
            if (parent >= 0) {
                depth[idx] = depth[parent] + 1;
            }

            for (int k = 1; k < maxlift; ++k) {
                int prev = lift[jump_base + k - 1];
                if (prev >= 0) {
                    lift[jump_base + k] = lift[prev * maxlift + (k - 1)];
                }
            }
        }
    }
}
