/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1835
 * Dataset record id: teacher::codenet_420d0539567f844a_variant_b::grounded_direct_v1
 * sample_id: codenet_420d0539567f844a_variant_b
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
void build_grid_preference_tree(const int *grid, int rows, int cols, int seed_r, int seed_c, int *visit_order, int *best_cost, int *parent)
{
    if (grid == 0 || visit_order == 0 || best_cost == 0 || parent == 0) {
        return;
    }
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (seed_r < 0 || seed_r >= rows || seed_c < 0 || seed_c >= cols) {
        return;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        visit_order[i] = -1;
        best_cost[i] = 2147483647;
        parent[i] = -1;
        i++;
    }

    int seed = seed_r * cols + seed_c;
    best_cost[seed] = 0;

    int picked = 0;
    while (picked < total) {
        int u = -1;
        int min_cost = 2147483647;

        i = 0;
        while (i < total) {
            if (visit_order[i] < 0 && best_cost[i] < min_cost) {
                min_cost = best_cost[i];
                u = i;
            }
            i++;
        }

        if (u < 0 || min_cost == 2147483647) {
            break;
        }

        visit_order[u] = picked;
        picked++;

        int ur = u / cols;
        int uc = u % cols;

        int k = 0;
        while (k < 4) {
            int vr = ur;
            int vc = uc;

            if (k == 0) {
                vr = ur - 1;
            } else if (k == 1) {
                vr = ur + 1;
            } else if (k == 2) {
                vc = uc - 1;
            } else {
                vc = uc + 1;
            }

            if (vr >= 0 && vr < rows && vc >= 0 && vc < cols) {
                int v = vr * cols + vc;
                if (visit_order[v] < 0) {
                    long long delta = (long long)grid[v] - (long long)grid[u];
                    if (delta < 0) {
                        delta = -delta;
                    }

                    long long candidate_ll = (long long)best_cost[u] + delta + 1;
                    int candidate = candidate_ll > 2147483647LL ? 2147483647 : (int)candidate_ll;

                    if (candidate < best_cost[v]) {
                        best_cost[v] = candidate;
                        parent[v] = u;
                    }
                }
            }

            k++;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_grid_preference_tree(const int *grid, int rows, int cols, int seed_r, int seed_c, int *visit_order, int *best_cost, int *parent)
{
    if (grid == 0 || visit_order == 0 || best_cost == 0 || parent == 0) {
        return;
    }
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (seed_r < 0 || seed_r >= rows || seed_c < 0 || seed_c >= cols) {
        return;
    }

    int total = rows * cols;

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(2147483647, vl);

        __riscv_vse32_v_i32m1((int32_t *)(visit_order + i), vneg1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(parent + i), vneg1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(best_cost + i), vmax, vl);

        i += (int)vl;
    }

    int seed = seed_r * cols + seed_c;
    best_cost[seed] = 0;

    int picked = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vinf = __riscv_vmv_v_x_i32m1(2147483647, vlmax);
    while (picked < total) {
        vint32m1_t vmin = vinf;

        i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vvisit = __riscv_vle32_v_i32m1((const int32_t *)(visit_order + i), vl);
            vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(best_cost + i), vl);

            vbool32_t m_unvis = __riscv_vmslt_vx_i32m1_b32(vvisit, 0, vl);
            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vinf, vcost, m_unvis, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, vsel, vl);

            i += (int)vl;
        }

        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinf, vlmax);
        int min_cost = __riscv_vmv_x_s_i32m1_i32(vred);
        if (min_cost == 2147483647) {
            break;
        }

        int u = -1;
        i = 0;
        while (i < total) {
            if (visit_order[i] < 0 && best_cost[i] == min_cost) {
                u = i;
                break;
            }
            i++;
        }
        if (u < 0) {
            break;
        }

        visit_order[u] = picked;
        picked++;

        int ur = u / cols;
        int uc = u % cols;

        int k = 0;
        while (k < 4) {
            int vr = ur;
            int vc = uc;

            if (k == 0) {
                vr = ur - 1;
            } else if (k == 1) {
                vr = ur + 1;
            } else if (k == 2) {
                vc = uc - 1;
            } else {
                vc = uc + 1;
            }

            if (vr >= 0 && vr < rows && vc >= 0 && vc < cols) {
                int v = vr * cols + vc;
                if (visit_order[v] < 0) {
                    long long delta = (long long)grid[v] - (long long)grid[u];
                    if (delta < 0) {
                        delta = -delta;
                    }

                    long long candidate_ll = (long long)best_cost[u] + delta + 1;
                    int candidate = candidate_ll > 2147483647LL ? 2147483647 : (int)candidate_ll;

                    if (candidate < best_cost[v]) {
                        best_cost[v] = candidate;
                        parent[v] = u;
                    }
                }
            }

            k++;
        }
    }
}
