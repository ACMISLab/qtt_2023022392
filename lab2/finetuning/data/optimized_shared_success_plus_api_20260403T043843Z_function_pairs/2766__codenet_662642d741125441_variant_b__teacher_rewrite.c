/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2766
 * Dataset record id: teacher::codenet_662642d741125441_variant_b::grounded_direct_v1
 * sample_id: codenet_662642d741125441_variant_b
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
void lift_grid_and_accumulate(const int *jump_table,
                              int node_count,
                              int levels,
                              const int *grid,
                              int rows,
                              int cols,
                              int dist,
                              int *lifted,
                              int *accum) {
    if (!jump_table || !grid || !lifted || !accum || rows <= 0 || cols <= 0 || levels <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            int id = grid[idx];
            int d = dist;

            for (int k = 0; k < levels; ++k) {
                if (id < 0 || id >= node_count) {
                    id = -1;
                    break;
                }
                if (d & 1) {
                    id = jump_table[id * levels + k];
                }
                d >>= 1;
                if (d == 0) {
                    break;
                }
            }

            lifted[idx] = id;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int sum = 0;
            int cnt = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = lifted[base + cc];
                    if (v >= 0) {
                        sum += v;
                        ++cnt;
                    }
                }
            }

            accum[r * cols + c] = (cnt > 0) ? sum : -1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void lift_grid_and_accumulate(const int *jump_table,
                              int node_count,
                              int levels,
                              const int *grid,
                              int rows,
                              int cols,
                              int dist,
                              int *lifted,
                              int *accum)
{
    if (!jump_table || !grid || !lifted || !accum || rows <= 0 || cols <= 0 || levels <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            int id = grid[idx];
            int d = dist;

            for (int k = 0; k < levels; ++k) {
                if (id < 0 || id >= node_count) {
                    id = -1;
                    break;
                }
                if (d & 1) {
                    id = jump_table[id * levels + k];
                }
                d >>= 1;
                if (d == 0) {
                    break;
                }
            }

            lifted[idx] = id;
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int *row_mid = lifted + r * cols;
        const int *row_up = (r > 0) ? (row_mid - cols) : 0;
        const int *row_down = (r + 1 < rows) ? (row_mid + cols) : 0;
        int *out_row = accum + r * cols;

        if (cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                int sum = 0;
                int cnt = 0;

                if (row_up) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        int v = row_up[cc];
                        if (v >= 0) {
                            sum += v;
                            ++cnt;
                        }
                    }
                }
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = row_mid[cc];
                    if (v >= 0) {
                        sum += v;
                        ++cnt;
                    }
                }
                if (row_down) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        int v = row_down[cc];
                        if (v >= 0) {
                            sum += v;
                            ++cnt;
                        }
                    }
                }

                out_row[c] = (cnt > 0) ? sum : -1;
            }
            continue;
        }

        for (int edge = 0; edge < 2; ++edge) {
            int c = edge ? (cols - 1) : 0;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;
            int cnt = 0;

            if (row_up) {
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = row_up[cc];
                    if (v >= 0) {
                        sum += v;
                        ++cnt;
                    }
                }
            }
            for (int cc = c0; cc <= c1; ++cc) {
                int v = row_mid[cc];
                if (v >= 0) {
                    sum += v;
                    ++cnt;
                }
            }
            if (row_down) {
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = row_down[cc];
                    if (v >= 0) {
                        sum += v;
                        ++cnt;
                    }
                }
            }

            out_row[c] = (cnt > 0) ? sum : -1;
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

            if (row_up) {
                const int32_t *p = (const int32_t *)row_up + (c - 1);
                vint32m1_t v0 = __riscv_vle32_v_i32m1(p, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(p + 1, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(p + 2, vl);

                vbool32_t m0 = __riscv_vmsge_vx_i32m1_b32(v0, 0, vl);
                vbool32_t m1 = __riscv_vmsge_vx_i32m1_b32(v1, 0, vl);
                vbool32_t m2 = __riscv_vmsge_vx_i32m1_b32(v2, 0, vl);

                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmax_vx_i32m1(v0, 0, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmax_vx_i32m1(v1, 0, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmax_vx_i32m1(v2, 0, vl), vl);

                vcnt = __riscv_vadd_vx_i32m1_m(m0, vcnt, 1, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m1, vcnt, 1, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m2, vcnt, 1, vl);
            }

            {
                const int32_t *p = (const int32_t *)row_mid + (c - 1);
                vint32m1_t v0 = __riscv_vle32_v_i32m1(p, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(p + 1, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(p + 2, vl);

                vbool32_t m0 = __riscv_vmsge_vx_i32m1_b32(v0, 0, vl);
                vbool32_t m1 = __riscv_vmsge_vx_i32m1_b32(v1, 0, vl);
                vbool32_t m2 = __riscv_vmsge_vx_i32m1_b32(v2, 0, vl);

                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmax_vx_i32m1(v0, 0, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmax_vx_i32m1(v1, 0, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmax_vx_i32m1(v2, 0, vl), vl);

                vcnt = __riscv_vadd_vx_i32m1_m(m0, vcnt, 1, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m1, vcnt, 1, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m2, vcnt, 1, vl);
            }

            if (row_down) {
                const int32_t *p = (const int32_t *)row_down + (c - 1);
                vint32m1_t v0 = __riscv_vle32_v_i32m1(p, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(p + 1, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(p + 2, vl);

                vbool32_t m0 = __riscv_vmsge_vx_i32m1_b32(v0, 0, vl);
                vbool32_t m1 = __riscv_vmsge_vx_i32m1_b32(v1, 0, vl);
                vbool32_t m2 = __riscv_vmsge_vx_i32m1_b32(v2, 0, vl);

                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmax_vx_i32m1(v0, 0, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmax_vx_i32m1(v1, 0, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmax_vx_i32m1(v2, 0, vl), vl);

                vcnt = __riscv_vadd_vx_i32m1_m(m0, vcnt, 1, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m1, vcnt, 1, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m2, vcnt, 1, vl);
            }

            vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vcnt, 0, vl);
            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vsum, -1, mzero, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vout, vl);

            c += (int)vl;
        }
    }
}
