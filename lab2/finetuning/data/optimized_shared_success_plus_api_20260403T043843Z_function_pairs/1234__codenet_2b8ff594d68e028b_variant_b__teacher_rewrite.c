/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1234
 * Dataset record id: teacher::codenet_2b8ff594d68e028b_variant_b::grounded_direct_v1
 * sample_id: codenet_2b8ff594d68e028b_variant_b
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
int build_neighborhood_seam(int rows, int cols,
                            const int energy[rows][cols],
                            int cost[rows][cols],
                            signed char parent[rows][cols]) {
    int i, j;

    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    for (j = 0; j < cols; ++j) {
        cost[0][j] = energy[0][j];
        parent[0][j] = 0;
    }

    for (i = 1; i < rows; ++i) {
        for (j = 0; j < cols; ++j) {
            int best_prev = cost[i - 1][j];
            signed char best_dir = 0;

            if (j > 0 && cost[i - 1][j - 1] < best_prev) {
                best_prev = cost[i - 1][j - 1];
                best_dir = -1;
            }
            if (j + 1 < cols && cost[i - 1][j + 1] < best_prev) {
                best_prev = cost[i - 1][j + 1];
                best_dir = 1;
            }

            int local_sum = energy[i][j];
            if (j > 0) {
                local_sum += energy[i][j - 1];
            }
            if (j + 1 < cols) {
                local_sum += energy[i][j + 1];
            }

            cost[i][j] = best_prev + local_sum;
            parent[i][j] = best_dir;
        }
    }

    int best_col = 0;
    int best_cost = cost[rows - 1][0];
    for (j = 1; j < cols; ++j) {
        if (cost[rows - 1][j] < best_cost) {
            best_cost = cost[rows - 1][j];
            best_col = j;
        }
    }

    return best_col;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_neighborhood_seam(int rows, int cols, const int energy[rows][cols],
                            int cost[rows][cols],
                            signed char parent[rows][cols]) {
    int i, j;

    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    for (j = 0; j < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
        vint32m1_t e = __riscv_vle32_v_i32m1(&energy[0][j], vl);
        __riscv_vse32_v_i32m1(&cost[0][j], e, vl);
        __riscv_vse8_v_i8mf4(&parent[0][j], __riscv_vmv_v_x_i8mf4(0, vl), vl);
        j += (int)vl;
    }

    for (i = 1; i < rows; ++i) {
        const int *prev = &cost[i - 1][0];
        const int *erow = &energy[i][0];
        int *crow = &cost[i][0];
        signed char *prow = &parent[i][0];

        if (cols == 1) {
            crow[0] = prev[0] + erow[0];
            prow[0] = 0;
            continue;
        }

        {
            int best_prev = prev[0];
            signed char best_dir = 0;
            if (prev[1] < best_prev) {
                best_prev = prev[1];
                best_dir = 1;
            }
            crow[0] = best_prev + erow[0] + erow[1];
            prow[0] = best_dir;
        }

        if (cols > 2) {
            int jv = 1;
            const int interior_end = cols - 1;
            while (jv < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - jv));

                vint32m1_t p_left = __riscv_vle32_v_i32m1(prev + (jv - 1), vl);
                vint32m1_t p_mid = __riscv_vle32_v_i32m1(prev + jv, vl);
                vint32m1_t p_right = __riscv_vle32_v_i32m1(prev + (jv + 1), vl);

                vint32m1_t e_left = __riscv_vle32_v_i32m1(erow + (jv - 1), vl);
                vint32m1_t e_mid = __riscv_vle32_v_i32m1(erow + jv, vl);
                vint32m1_t e_right = __riscv_vle32_v_i32m1(erow + (jv + 1), vl);

                vint32m1_t local_sum = __riscv_vadd_vv_i32m1(e_mid, e_left, vl);
                local_sum = __riscv_vadd_vv_i32m1(local_sum, e_right, vl);

                vint32m1_t best_prev = p_mid;
                vint8mf4_t best_dir = __riscv_vmv_v_x_i8mf4(0, vl);

                vbool32_t m_left = __riscv_vmslt_vv_i32m1_b32(p_left, best_prev, vl);
                best_prev = __riscv_vmin_vv_i32m1(best_prev, p_left, vl);
                best_dir = __riscv_vmerge_vxm_i8mf4(best_dir, -1, m_left, vl);

                vbool32_t m_right = __riscv_vmslt_vv_i32m1_b32(p_right, best_prev, vl);
                best_prev = __riscv_vmin_vv_i32m1(best_prev, p_right, vl);
                best_dir = __riscv_vmerge_vxm_i8mf4(best_dir, 1, m_right, vl);

                vint32m1_t cost_v = __riscv_vadd_vv_i32m1(best_prev, local_sum, vl);
                __riscv_vse32_v_i32m1(crow + jv, cost_v, vl);
                __riscv_vse8_v_i8mf4(prow + jv, best_dir, vl);

                jv += (int)vl;
            }
        }

        {
            const int j_last = cols - 1;
            int best_prev = prev[j_last];
            signed char best_dir = 0;
            if (prev[j_last - 1] < best_prev) {
                best_prev = prev[j_last - 1];
                best_dir = -1;
            }
            crow[j_last] = best_prev + erow[j_last] + erow[j_last - 1];
            prow[j_last] = best_dir;
        }
    }

    int best_col = 0;
    int best_cost = cost[rows - 1][0];
    for (j = 1; j < cols; ++j) {
        if (cost[rows - 1][j] < best_cost) {
            best_cost = cost[rows - 1][j];
            best_col = j;
        }
    }
    return best_col;
}
