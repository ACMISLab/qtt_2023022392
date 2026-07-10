/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0483
 * Dataset record id: teacher::codenet_0dd724f7be24f6b8_variant_b::grounded_direct_v1
 * sample_id: codenet_0dd724f7be24f6b8_variant_b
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
int relax_grid_distances(int rows, int cols, const int cost[rows][cols], int dist[rows][cols], int max_rounds)
{
    int round = 0;
    if (rows <= 0 || cols <= 0 || max_rounds <= 0) {
        return 0;
    }

    int changed = 1;
    while (round < max_rounds && changed) {
        int r = 0;
        changed = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int best = dist[r][c];

                if (r > 0) {
                    int cand = dist[r - 1][c] + cost[r][c];
                    if (cand < best) {
                        best = cand;
                    }
                }
                if (r + 1 < rows) {
                    int cand = dist[r + 1][c] + cost[r][c];
                    if (cand < best) {
                        best = cand;
                    }
                }
                if (c > 0) {
                    int cand = dist[r][c - 1] + cost[r][c];
                    if (cand < best) {
                        best = cand;
                    }
                }
                if (c + 1 < cols) {
                    int cand = dist[r][c + 1] + cost[r][c];
                    if (cand < best) {
                        best = cand;
                    }
                }

                if (best < dist[r][c]) {
                    dist[r][c] = best;
                    changed = 1;
                }
                c++;
            }
            r++;
        }
        round++;
    }

    return round;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_grid_distances(int rows, int cols, const int cost[rows][cols], int dist[rows][cols], int max_rounds)
{
    int round = 0;
    if (rows <= 0 || cols <= 0 || max_rounds <= 0) {
        return 0;
    }

    int changed = 1;
    while (round < max_rounds && changed) {
        changed = 0;
        for (int r = 0; r < rows; ++r) {
            int c = 0;
            while (c + 1 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                const int32_t *costp = (const int32_t *)&cost[r][c];
                int32_t *distp = (int32_t *)&dist[r][c];

                vint32m1_t vcost = __riscv_vle32_v_i32m1(costp, vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1(distp, vl);

                vint32m1_t vbest = vcur;

                if (r > 0) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)&dist[r - 1][c], vl);
                    vint32m1_t vcand = __riscv_vadd_vv_i32m1(vup, vcost, vl);
                    vbest = __riscv_vmin_vv_i32m1(vbest, vcand, vl);
                }
                if (r + 1 < rows) {
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)&dist[r + 1][c], vl);
                    vint32m1_t vcand = __riscv_vadd_vv_i32m1(vdown, vcost, vl);
                    vbest = __riscv_vmin_vv_i32m1(vbest, vcand, vl);
                }

                {
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)&dist[r][c + 1], vl);
                    vint32m1_t vcand = __riscv_vadd_vv_i32m1(vright, vcost, vl);
                    vbest = __riscv_vmin_vv_i32m1(vbest, vcand, vl);
                }

                vint32m1_t psum = vcost;
                vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
                for (size_t offset = 1; offset < vl; offset <<= 1) {
                    vint32m1_t shifted = __riscv_vslideup_vx_i32m1(zero, psum, offset, vl);
                    psum = __riscv_vadd_vv_i32m1(psum, shifted, vl);
                }

                vint32m1_t s = __riscv_vsub_vv_i32m1(vbest, psum, vl);
                int32_t left_val = (c > 0) ? dist[r][c - 1] : 2147483647;
                vint32m1_t vleft = __riscv_vmv_v_x_i32m1(left_val, vl);
                s = __riscv_vmin_vv_i32m1(s, vleft, vl);

                vint32m1_t pmin = s;
                vint32m1_t vinf = __riscv_vmv_v_x_i32m1(2147483647, vl);
                for (size_t offset = 1; offset < vl; offset <<= 1) {
                    vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vinf, pmin, offset, vl);
                    pmin = __riscv_vmin_vv_i32m1(pmin, shifted, vl);
                }

                vint32m1_t vnew = __riscv_vadd_vv_i32m1(pmin, psum, vl);

                vbool32_t m_changed = __riscv_vmslt_vv_i32m1_b32(vnew, vcur, vl);
                if (__riscv_vcpop_m_b32(m_changed, vl) != 0) {
                    changed = 1;
                }
                __riscv_vse32_v_i32m1(distp, vnew, vl);

                c += (int)vl;
            }

            {
                int c_last = cols - 1;
                int old_val = dist[r][c_last];
                int best = old_val;
                int cell_cost = cost[r][c_last];

                if (r > 0) {
                    int cand = dist[r - 1][c_last] + cell_cost;
                    if (cand < best) {
                        best = cand;
                    }
                }
                if (r + 1 < rows) {
                    int cand = dist[r + 1][c_last] + cell_cost;
                    if (cand < best) {
                        best = cand;
                    }
                }
                if (c_last > 0) {
                    int cand = dist[r][c_last - 1] + cell_cost;
                    if (cand < best) {
                        best = cand;
                    }
                }

                if (best < old_val) {
                    dist[r][c_last] = best;
                    changed = 1;
                }
            }
        }
        round++;
    }

    return round;
}
