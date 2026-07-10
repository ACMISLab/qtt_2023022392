/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4284
 * Dataset record id: teacher::codenet_a47c51ea2f6b16af_variant_b::grounded_direct_v1
 * sample_id: codenet_a47c51ea2f6b16af_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_fp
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
void build_lifted_cost_grid(int n, int levels, const int *parent, const double *edge_cost,
                            int *ancestor_grid, double *cost_grid, double *smoothed_grid) {
    if (n <= 0 || levels <= 0 || parent == 0 || edge_cost == 0 ||
        ancestor_grid == 0 || cost_grid == 0 || smoothed_grid == 0) {
        return;
    }

    for (int i = 0; i < n; ++i) {
        int p = parent[i];
        if (p < 0 || p >= n) {
            p = i;
        }
        ancestor_grid[i * levels] = p;
        cost_grid[i * levels] = edge_cost[i];
    }

    for (int k = 1; k < levels; ++k) {
        for (int i = 0; i < n; ++i) {
            int row = i * levels;
            int mid = ancestor_grid[row + (k - 1)];
            if (mid < 0 || mid >= n) {
                mid = i;
            }

            int mid_row = mid * levels;
            int anc = ancestor_grid[mid_row + (k - 1)];
            if (anc < 0 || anc >= n) {
                anc = mid;
            }

            ancestor_grid[row + k] = anc;
            cost_grid[row + k] = cost_grid[row + (k - 1)] + cost_grid[mid_row + (k - 1)];
        }
    }

    const int block_i = 32;
    const int block_k = 8;

    for (int i0 = 0; i0 < n; i0 += block_i) {
        int i_end = i0 + block_i;
        if (i_end > n) {
            i_end = n;
        }

        for (int k0 = 0; k0 < levels; k0 += block_k) {
            int k_end = k0 + block_k;
            if (k_end > levels) {
                k_end = levels;
            }

            for (int i = i0; i < i_end; ++i) {
                int row = i * levels;
                for (int k = k0; k < k_end; ++k) {
                    double sum = cost_grid[row + k];
                    int count = 1;

                    if (i > 0) {
                        sum += cost_grid[(i - 1) * levels + k];
                        ++count;
                    }
                    if (i + 1 < n) {
                        sum += cost_grid[(i + 1) * levels + k];
                        ++count;
                    }
                    if (k > 0) {
                        sum += cost_grid[row + (k - 1)];
                        ++count;
                    }
                    if (k + 1 < levels) {
                        sum += cost_grid[row + (k + 1)];
                        ++count;
                    }

                    smoothed_grid[row + k] = sum / (double)count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_lifted_cost_grid(int n, int levels, const int *parent, const double *edge_cost, int *ancestor_grid, double *cost_grid, double *smoothed_grid)
{
    if (n <= 0 || levels <= 0 || parent == 0 || edge_cost == 0 ||
        ancestor_grid == 0 || cost_grid == 0 || smoothed_grid == 0) {
        return;
    }

    for (int i = 0; i < n; ++i) {
        int p = parent[i];
        if (p < 0 || p >= n) {
            p = i;
        }
        ancestor_grid[i * levels] = p;
        cost_grid[i * levels] = edge_cost[i];
    }

    for (int k = 1; k < levels; ++k) {
        for (int i = 0; i < n; ++i) {
            int row = i * levels;
            int mid = ancestor_grid[row + (k - 1)];
            if (mid < 0 || mid >= n) {
                mid = i;
            }

            int mid_row = mid * levels;
            int anc = ancestor_grid[mid_row + (k - 1)];
            if (anc < 0 || anc >= n) {
                anc = mid;
            }

            ancestor_grid[row + k] = anc;
            cost_grid[row + k] = cost_grid[row + (k - 1)] + cost_grid[mid_row + (k - 1)];
        }
    }

    if (n < 3 || levels < 3) {
        for (int i = 0; i < n; ++i) {
            int row = i * levels;
            for (int k = 0; k < levels; ++k) {
                double sum = cost_grid[row + k];
                int count = 1;

                if (i > 0) {
                    sum += cost_grid[(i - 1) * levels + k];
                    ++count;
                }
                if (i + 1 < n) {
                    sum += cost_grid[(i + 1) * levels + k];
                    ++count;
                }
                if (k > 0) {
                    sum += cost_grid[row + (k - 1)];
                    ++count;
                }
                if (k + 1 < levels) {
                    sum += cost_grid[row + (k + 1)];
                    ++count;
                }

                smoothed_grid[row + k] = sum / (double)count;
            }
        }
        return;
    }

    for (int i = 0; i < n; ++i) {
        int row = i * levels;

        if (i == 0 || i == (n - 1)) {
            for (int k = 0; k < levels; ++k) {
                double sum = cost_grid[row + k];
                int count = 1;

                if (i > 0) {
                    sum += cost_grid[(i - 1) * levels + k];
                    ++count;
                }
                if (i + 1 < n) {
                    sum += cost_grid[(i + 1) * levels + k];
                    ++count;
                }
                if (k > 0) {
                    sum += cost_grid[row + (k - 1)];
                    ++count;
                }
                if (k + 1 < levels) {
                    sum += cost_grid[row + (k + 1)];
                    ++count;
                }

                smoothed_grid[row + k] = sum / (double)count;
            }
            continue;
        }

        {
            double sum0 = cost_grid[row] +
                          cost_grid[(i - 1) * levels] +
                          cost_grid[(i + 1) * levels] +
                          cost_grid[row + 1];
            smoothed_grid[row] = sum0 / 4.0;
        }

        int k = 1;
        while (k < levels - 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)((levels - 1) - k));

            const double *rowp = cost_grid + row;
            const double *upp = rowp - levels;
            const double *downp = rowp + levels;
            double *outp = smoothed_grid + row;

            vfloat64m1_t vcenter = __riscv_vle64_v_f64m1(rowp + k, vl);
            vfloat64m1_t vup = __riscv_vle64_v_f64m1(upp + k, vl);
            vfloat64m1_t vdown = __riscv_vle64_v_f64m1(downp + k, vl);
            vfloat64m1_t vleft = __riscv_vle64_v_f64m1(rowp + k - 1, vl);
            vfloat64m1_t vright = __riscv_vle64_v_f64m1(rowp + k + 1, vl);

            vfloat64m1_t vsum = __riscv_vfadd_vv_f64m1(vcenter, vup, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vdown, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vleft, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vright, vl);
            vfloat64m1_t vout = __riscv_vfdiv_vf_f64m1(vsum, 5.0, vl);
            __riscv_vse64_v_f64m1(outp + k, vout, vl);

            k += (int)vl;
        }

        {
            int kl = levels - 1;
            double suml = cost_grid[row + kl] +
                          cost_grid[(i - 1) * levels + kl] +
                          cost_grid[(i + 1) * levels + kl] +
                          cost_grid[row + kl - 1];
            smoothed_grid[row + kl] = suml / 4.0;
        }
    }
}
