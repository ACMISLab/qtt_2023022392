/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2596
 * Dataset record id: teacher::codenet_5e587f8d88e0faa7_variant_b::grounded_direct_v1
 * sample_id: codenet_5e587f8d88e0faa7_variant_b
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
int accumulate_upper_triangle_neighbors(int size, const int adj[size][size], int no_edge, int *row_cost) {
    int total = 0;
    for (int i = 0; i < size; ++i) {
        int row_sum = 0;
        for (int j = i + 1; j < size; ++j) {
            int w = adj[i][j];
            if (w >= no_edge) {
                continue;
            }

            int neighbor_sum = 0;
            int neighbor_count = 0;

            if (i > 0 && adj[i - 1][j] < no_edge) {
                neighbor_sum += adj[i - 1][j];
                ++neighbor_count;
            }
            if (i + 1 < size && adj[i + 1][j] < no_edge) {
                neighbor_sum += adj[i + 1][j];
                ++neighbor_count;
            }
            if (j > i + 1 && adj[i][j - 1] < no_edge) {
                neighbor_sum += adj[i][j - 1];
                ++neighbor_count;
            }
            if (j + 1 < size && adj[i][j + 1] < no_edge) {
                neighbor_sum += adj[i][j + 1];
                ++neighbor_count;
            }

            if (neighbor_count > 0) {
                w = (2 * w + neighbor_sum) / (neighbor_count + 2);
            }
            row_sum += w;
        }

        if (row_cost != 0) {
            row_cost[i] = row_sum;
        }
        total += row_sum;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_upper_triangle_neighbors(int size, const int adj[size][size], int no_edge, int *row_cost)
{
    int total = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    for (int i = 0; i < size; ++i) {
        int row_sum_scalar = 0;

        int j0 = i + 1;
        if (j0 < size) {
            int w0 = adj[i][j0];
            if (w0 < no_edge) {
                int neighbor_sum = 0;
                int neighbor_count = 0;

                if (i > 0) {
                    int up = adj[i - 1][j0];
                    if (up < no_edge) {
                        neighbor_sum += up;
                        ++neighbor_count;
                    }
                }
                if (i + 1 < size) {
                    int down = adj[i + 1][j0];
                    if (down < no_edge) {
                        neighbor_sum += down;
                        ++neighbor_count;
                    }
                }
                if (j0 + 1 < size) {
                    int right = adj[i][j0 + 1];
                    if (right < no_edge) {
                        neighbor_sum += right;
                        ++neighbor_count;
                    }
                }

                if (neighbor_count > 0) {
                    w0 = (2 * w0 + neighbor_sum) / (neighbor_count + 2);
                }
                row_sum_scalar += w0;
            }
        }

        vint32m1_t row_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int j = i + 2;
        while (j <= size - 2) {
            size_t n = (size_t)(size - 1 - j);
            size_t vl = __riscv_vsetvl_e32m1(n);

            const int32_t *row = (const int32_t *)&adj[i][0];

            vint32m1_t w = __riscv_vle32_v_i32m1(row + j, vl);
            vbool32_t m_valid = __riscv_vmslt_vx_i32m1_b32(w, no_edge, vl);

            vint32m1_t zero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t nsum = zero32;
            vint32m1_t ncnt = zero32;

            if (i > 0) {
                const int32_t *up_row = (const int32_t *)&adj[i - 1][0];
                vint32m1_t up = __riscv_vle32_v_i32m1(up_row + j, vl);
                vbool32_t m = __riscv_vmslt_vx_i32m1_b32(up, no_edge, vl);
                vint32m1_t addv = __riscv_vmerge_vvm_i32m1(zero32, up, m, vl);
                nsum = __riscv_vadd_vv_i32m1(nsum, addv, vl);
                vint32m1_t inc = __riscv_vmerge_vxm_i32m1(zero32, 1, m, vl);
                ncnt = __riscv_vadd_vv_i32m1(ncnt, inc, vl);
            }

            if (i + 1 < size) {
                const int32_t *dn_row = (const int32_t *)&adj[i + 1][0];
                vint32m1_t dn = __riscv_vle32_v_i32m1(dn_row + j, vl);
                vbool32_t m = __riscv_vmslt_vx_i32m1_b32(dn, no_edge, vl);
                vint32m1_t addv = __riscv_vmerge_vvm_i32m1(zero32, dn, m, vl);
                nsum = __riscv_vadd_vv_i32m1(nsum, addv, vl);
                vint32m1_t inc = __riscv_vmerge_vxm_i32m1(zero32, 1, m, vl);
                ncnt = __riscv_vadd_vv_i32m1(ncnt, inc, vl);
            }

            {
                vint32m1_t left = __riscv_vle32_v_i32m1(row + (j - 1), vl);
                vbool32_t m = __riscv_vmslt_vx_i32m1_b32(left, no_edge, vl);
                vint32m1_t addv = __riscv_vmerge_vvm_i32m1(zero32, left, m, vl);
                nsum = __riscv_vadd_vv_i32m1(nsum, addv, vl);
                vint32m1_t inc = __riscv_vmerge_vxm_i32m1(zero32, 1, m, vl);
                ncnt = __riscv_vadd_vv_i32m1(ncnt, inc, vl);
            }

            {
                vint32m1_t right = __riscv_vle32_v_i32m1(row + (j + 1), vl);
                vbool32_t m = __riscv_vmslt_vx_i32m1_b32(right, no_edge, vl);
                vint32m1_t addv = __riscv_vmerge_vvm_i32m1(zero32, right, m, vl);
                nsum = __riscv_vadd_vv_i32m1(nsum, addv, vl);
                vint32m1_t inc = __riscv_vmerge_vxm_i32m1(zero32, 1, m, vl);
                ncnt = __riscv_vadd_vv_i32m1(ncnt, inc, vl);
            }

            vint32m1_t two_w = __riscv_vadd_vv_i32m1(w, w, vl);
            vint32m1_t numer = __riscv_vadd_vv_i32m1(two_w, nsum, vl);
            vint32m1_t denom = __riscv_vadd_vx_i32m1(ncnt, 2, vl);
            vint32m1_t new_w = __riscv_vdiv_vv_i32m1(numer, denom, vl);

            new_w = __riscv_vmerge_vvm_i32m1(zero32, new_w, m_valid, vl);
            row_acc = __riscv_vadd_vv_i32m1(row_acc, new_w, vl);

            j += (int)vl;
        }

        if (i + 2 < size) {
            int j_last = size - 1;
            int w = adj[i][j_last];
            if (w < no_edge) {
                int neighbor_sum = 0;
                int neighbor_count = 0;

                if (i > 0) {
                    int up = adj[i - 1][j_last];
                    if (up < no_edge) {
                        neighbor_sum += up;
                        ++neighbor_count;
                    }
                }
                if (i + 1 < size) {
                    int down = adj[i + 1][j_last];
                    if (down < no_edge) {
                        neighbor_sum += down;
                        ++neighbor_count;
                    }
                }
                if (j_last > i + 1) {
                    int left = adj[i][j_last - 1];
                    if (left < no_edge) {
                        neighbor_sum += left;
                        ++neighbor_count;
                    }
                }

                if (neighbor_count > 0) {
                    w = (2 * w + neighbor_sum) / (neighbor_count + 2);
                }
                row_sum_scalar += w;
            }
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(row_acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        int row_sum = row_sum_scalar + __riscv_vmv_x_s_i32m1_i32(red);

        if (row_cost != 0) {
            row_cost[i] = row_sum;
        }
        total += row_sum;
    }

    return total;
}
