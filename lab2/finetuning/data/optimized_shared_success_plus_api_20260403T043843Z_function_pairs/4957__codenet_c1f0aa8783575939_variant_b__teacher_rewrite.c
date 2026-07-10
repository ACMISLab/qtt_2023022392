/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4957
 * Dataset record id: teacher::codenet_c1f0aa8783575939_variant_b::grounded_direct_v1
 * sample_id: codenet_c1f0aa8783575939_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_strictly_increasing_row_sums(const int *matrix, int rows, int cols, int target_sum, int lower_bound) {
    if (rows < 0 || cols <= 0 || target_sum < 0) {
        return 0;
    }
    if (lower_bound < 0) {
        lower_bound = 0;
    }
    if (lower_bound > 10) {
        return 0;
    }
    if (rows == 0) {
        return target_sum == 0 ? 1 : 0;
    }
    if (matrix == 0) {
        return 0;
    }

    int next[11][target_sum + 1];
    int curr[11][target_sum + 1];

    for (int lb = 0; lb <= 10; ++lb) {
        for (int s = 0; s <= target_sum; ++s) {
            next[lb][s] = (s == 0) ? 1 : 0;
        }
    }

    for (int r = rows - 1; r >= 0; --r) {
        for (int lb = 0; lb <= 10; ++lb) {
            for (int s = 0; s <= target_sum; ++s) {
                long long ways = 0;
                for (int c = 0; c < cols; ++c) {
                    int v = matrix[r * cols + c];
                    if (v < lb || v > 9 || v > s) {
                        continue;
                    }
                    ways += (long long)next[v + 1][s - v];
                    if (ways > 2147483647LL) {
                        ways = 2147483647LL;
                        break;
                    }
                }
                curr[lb][s] = (int)ways;
            }
        }

        for (int lb = 0; lb <= 10; ++lb) {
            for (int s = 0; s <= target_sum; ++s) {
                next[lb][s] = curr[lb][s];
            }
        }
    }

    return next[lower_bound][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strictly_increasing_row_sums(const int *matrix, int rows, int cols, int target_sum, int lower_bound)
{
    if (rows < 0 || cols <= 0 || target_sum < 0) {
        return 0;
    }
    if (lower_bound < 0) {
        lower_bound = 0;
    }
    if (lower_bound > 10) {
        return 0;
    }
    if (rows == 0) {
        return target_sum == 0 ? 1 : 0;
    }
    if (matrix == 0) {
        return 0;
    }

    int next[11][target_sum + 1];
    int curr[11][target_sum + 1];

    for (int lb = 0; lb <= 10; ++lb) {
        next[lb][0] = 1;
        for (int s = 1; s <= target_sum; ++s) {
            next[lb][s] = 0;
        }
    }

    for (int r = rows - 1; r >= 0; --r) {
        const int *row_ptr = matrix + r * cols;

        for (int lb = 0; lb <= 10; ++lb) {
            for (int s = 0; s <= target_sum; ++s) {
                if (lb > 9 || lb > s) {
                    curr[lb][s] = 0;
                    continue;
                }

                const int vmax = (s < 9) ? s : 9;
                int add_tbl[10] = {0};
                for (int v = lb; v <= vmax; ++v) {
                    add_tbl[v] = next[v + 1][s - v];
                }

                size_t vlmax = __riscv_vsetvlmax_e32m1();
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);

                    for (int v = lb; v <= vmax; ++v) {
                        int add = add_tbl[v];
                        if (!add) {
                            continue;
                        }
                        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vvals, v, vl);
                        vacc = __riscv_vadd_vx_i64m2_m(m_eq, vacc, (int64_t)add, vl);
                    }

                    c += (int)vl;
                }

                vint64m1_t vinit0 = __riscv_vmv_v_x_i64m1(0, vlmax);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit0, vlmax);
                long long ways = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
                if (ways > 2147483647LL) {
                    ways = 2147483647LL;
                }
                curr[lb][s] = (int)ways;
            }
        }

        for (int lb = 0; lb <= 10; ++lb) {
            int s = 0;
            while (s <= target_sum) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(target_sum + 1 - s));
                vint32m1_t v = __riscv_vle32_v_i32m1(curr[lb] + s, vl);
                __riscv_vse32_v_i32m1(next[lb] + s, v, vl);
                s += (int)vl;
            }
        }
    }

    return next[lower_bound][target_sum];
}
