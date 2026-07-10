/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3062
 * Dataset record id: teacher::codenet_7233c0dcf7495bb4_variant_b::grounded_direct_v1
 * sample_id: codenet_7233c0dcf7495bb4_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int relax_grid_min_cost(int rows, int cols, int passes, const int *weight, int *dist, int *scratch)
{
    if (rows <= 0 || cols <= 0 || passes <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        scratch[idx] = dist[idx];
    }

    int rounds_with_change = 0;

    for (int p = 0; p < passes; ++p) {
        int changed = 0;

        for (int i = 0; i < rows; ++i) {
            int row_base = i * cols;
            for (int j = 0; j < cols; ++j) {
                int idx = row_base + j;
                int best = scratch[idx];
                int step = weight[idx];
                int cand;

                if (i > 0) {
                    cand = scratch[idx - cols] + step;
                    if (cand < best) {
                        best = cand;
                    }
                }
                if (i + 1 < rows) {
                    cand = scratch[idx + cols] + step;
                    if (cand < best) {
                        best = cand;
                    }
                }
                if (j > 0) {
                    cand = scratch[idx - 1] + step;
                    if (cand < best) {
                        best = cand;
                    }
                }
                if (j + 1 < cols) {
                    cand = scratch[idx + 1] + step;
                    if (cand < best) {
                        best = cand;
                    }
                }

                dist[idx] = best;
                if (best != scratch[idx]) {
                    changed = 1;
                }
            }
        }

        for (int idx = 0; idx < total; ++idx) {
            scratch[idx] = dist[idx];
        }

        if (!changed) {
            break;
        }
        ++rounds_with_change;
    }

    return rounds_with_change;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_grid_min_cost(int rows, int cols, int passes, const int *weight, int *dist, int *scratch)
{
    if (rows <= 0 || cols <= 0 || passes <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(dist + idx), vl);
        __riscv_vse32_v_i32m1((int32_t *)(scratch + idx), v, vl);
        idx += (int)vl;
    }

    int rounds_with_change = 0;

    for (int p = 0; p < passes; ++p) {
        int changed = 0;

        for (int i = 0; i < rows; ++i) {
            int row_base = i * cols;
            int has_up = (i > 0);
            int has_down = (i + 1 < rows);

            if (cols == 1) {
                int idx = row_base;
                int best = scratch[idx];
                int step = weight[idx];
                int cand;

                if (has_up) {
                    cand = scratch[idx - cols] + step;
                    if (cand < best) best = cand;
                }
                if (has_down) {
                    cand = scratch[idx + cols] + step;
                    if (cand < best) best = cand;
                }

                dist[idx] = best;
                if (best != scratch[idx]) changed = 1;
                continue;
            }

            {
                int j = 0;
                int idx = row_base + j;
                int best = scratch[idx];
                int step = weight[idx];
                int cand;

                if (has_up) {
                    cand = scratch[idx - cols] + step;
                    if (cand < best) best = cand;
                }
                if (has_down) {
                    cand = scratch[idx + cols] + step;
                    if (cand < best) best = cand;
                }
                cand = scratch[idx + 1] + step;
                if (cand < best) best = cand;

                dist[idx] = best;
                if (best != scratch[idx]) changed = 1;
            }

            if (cols > 2) {
                int j = 1;
                while (j < cols - 1) {
                    int remaining = (cols - 1) - j;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    int idx = row_base + j;

                    vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(scratch + idx), vl);
                    vint32m1_t vstep = __riscv_vle32_v_i32m1((const int32_t *)(weight + idx), vl);

                    vint32m1_t vbest = vcur;

                    if (has_up) {
                        vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(scratch + idx - cols), vl);
                        vup = __riscv_vadd_vv_i32m1(vup, vstep, vl);
                        vbest = __riscv_vmin_vv_i32m1(vbest, vup, vl);
                    }
                    if (has_down) {
                        vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(scratch + idx + cols), vl);
                        vdown = __riscv_vadd_vv_i32m1(vdown, vstep, vl);
                        vbest = __riscv_vmin_vv_i32m1(vbest, vdown, vl);
                    }

                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(scratch + idx - 1), vl);
                    vleft = __riscv_vadd_vv_i32m1(vleft, vstep, vl);
                    vbest = __riscv_vmin_vv_i32m1(vbest, vleft, vl);

                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(scratch + idx + 1), vl);
                    vright = __riscv_vadd_vv_i32m1(vright, vstep, vl);
                    vbest = __riscv_vmin_vv_i32m1(vbest, vright, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(dist + idx), vbest, vl);

                    vbool32_t diff = __riscv_vmsne_vv_i32m1_b32(vbest, vcur, vl);
                    if (__riscv_vfirst_m_b32(diff, vl) >= 0) {
                        changed = 1;
                    }

                    j += (int)vl;
                }
            }

            {
                int j = cols - 1;
                int idx = row_base + j;
                int best = scratch[idx];
                int step = weight[idx];
                int cand;

                if (has_up) {
                    cand = scratch[idx - cols] + step;
                    if (cand < best) best = cand;
                }
                if (has_down) {
                    cand = scratch[idx + cols] + step;
                    if (cand < best) best = cand;
                }
                cand = scratch[idx - 1] + step;
                if (cand < best) best = cand;

                dist[idx] = best;
                if (best != scratch[idx]) changed = 1;
            }
        }

        for (int idx = 0; idx < total;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(dist + idx), vl);
            __riscv_vse32_v_i32m1((int32_t *)(scratch + idx), v, vl);
            idx += (int)vl;
        }

        if (!changed) {
            break;
        }
        ++rounds_with_change;
    }

    return rounds_with_change;
}
