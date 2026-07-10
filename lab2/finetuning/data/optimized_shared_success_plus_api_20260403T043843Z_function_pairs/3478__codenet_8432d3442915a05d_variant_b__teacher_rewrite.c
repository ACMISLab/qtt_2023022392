/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3478
 * Dataset record id: teacher::codenet_8432d3442915a05d_variant_b::grounded_direct_v1
 * sample_id: codenet_8432d3442915a05d_variant_b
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
unsigned long long count_increasing_column_sum_paths(const int *matrix, int rows, int cols, int start_col, int target_sum) {
    enum { MAX_COLS = 64, MAX_SUM = 2048, BLOCK = 8 };
    unsigned long long prev[MAX_COLS][MAX_SUM + 1];
    unsigned long long curr[MAX_COLS][MAX_SUM + 1];

    if (!matrix || rows <= 0 || cols <= 0 || cols > MAX_COLS || target_sum < 0 || target_sum > MAX_SUM) {
        return 0;
    }
    if (start_col < 0) {
        start_col = 0;
    }
    if (start_col >= cols) {
        return 0;
    }

    for (int c = 0; c < cols; ++c) {
        for (int s = 0; s <= target_sum; ++s) {
            prev[c][s] = 0;
        }
    }

    for (int block_col = start_col; block_col < cols; block_col += BLOCK) {
        int block_end = block_col + BLOCK;
        if (block_end > cols) {
            block_end = cols;
        }
        for (int c = block_col; c < block_end; ++c) {
            int v = matrix[c];
            if (v >= 0 && v <= target_sum) {
                prev[c][v] = 1;
            }
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s <= target_sum; ++s) {
                curr[c][s] = 0;
            }
        }

        int row_base = r * cols;
        for (int block_col = 0; block_col < cols; block_col += BLOCK) {
            int block_end = block_col + BLOCK;
            if (block_end > cols) {
                block_end = cols;
            }
            for (int c = block_col; c < block_end; ++c) {
                int v = matrix[row_base + c];
                if (v < 0 || v > target_sum) {
                    continue;
                }
                for (int pc = 0; pc < c; ++pc) {
                    for (int s = v; s <= target_sum; ++s) {
                        curr[c][s] += prev[pc][s - v];
                    }
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s <= target_sum; ++s) {
                prev[c][s] = curr[c][s];
            }
        }
    }

    unsigned long long total = 0;
    for (int c = 0; c < cols; ++c) {
        total += prev[c][target_sum];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long count_increasing_column_sum_paths(const int *matrix, int rows, int cols, int start_col, int target_sum) {
    enum { MAX_COLS = 64, MAX_SUM = 2048, BLOCK = 8 };
    unsigned long prev[MAX_COLS][MAX_SUM + 1];
    unsigned long curr[MAX_COLS][MAX_SUM + 1];

    if (!matrix || rows <= 0 || cols <= 0 || cols > MAX_COLS || target_sum < 0 || target_sum > MAX_SUM) {
        return 0;
    }
    if (start_col < 0) {
        start_col = 0;
    }
    if (start_col >= cols) {
        return 0;
    }

    {
        int sum_len = target_sum + 1;
        for (int c = 0; c < cols; ++c) {
            int s = 0;
            while (s < sum_len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(sum_len - s));
                vuint64m1_t vz = __riscv_vmv_v_x_u64m1(0, vl);
                __riscv_vse64_v_u64m1(&prev[c][s], vz, vl);
                s += (int)vl;
            }
        }
    }

    for (int block_col = start_col; block_col < cols; block_col += BLOCK) {
        int block_end = block_col + BLOCK;
        if (block_end > cols) {
            block_end = cols;
        }
        for (int c = block_col; c < block_end; ++c) {
            int v = matrix[c];
            if (v >= 0 && v <= target_sum) {
                prev[c][v] = 1;
            }
        }
    }

    for (int r = 1; r < rows; ++r) {
        int sum_len = target_sum + 1;

        for (int c = 0; c < cols; ++c) {
            int s = 0;
            while (s < sum_len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(sum_len - s));
                vuint64m1_t vz = __riscv_vmv_v_x_u64m1(0, vl);
                __riscv_vse64_v_u64m1(&curr[c][s], vz, vl);
                s += (int)vl;
            }
        }

        int row_base = r * cols;
        for (int block_col = 0; block_col < cols; block_col += BLOCK) {
            int block_end = block_col + BLOCK;
            if (block_end > cols) {
                block_end = cols;
            }
            for (int c = block_col; c < block_end; ++c) {
                int v = matrix[row_base + c];
                if (v < 0 || v > target_sum) {
                    continue;
                }

                int span = target_sum - v + 1;
                for (int pc = 0; pc < c; ++pc) {
                    int off = 0;
                    while (off < span) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(span - off));
                        vuint64m1_t vcurr = __riscv_vle64_v_u64m1(&curr[c][v + off], vl);
                        vuint64m1_t vprev = __riscv_vle64_v_u64m1(&prev[pc][off], vl);
                        vuint64m1_t vsum = __riscv_vadd_vv_u64m1(vcurr, vprev, vl);
                        __riscv_vse64_v_u64m1(&curr[c][v + off], vsum, vl);
                        off += (int)vl;
                    }
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            int s = 0;
            while (s < sum_len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(sum_len - s));
                vuint64m1_t vsrc = __riscv_vle64_v_u64m1(&curr[c][s], vl);
                __riscv_vse64_v_u64m1(&prev[c][s], vsrc, vl);
                s += (int)vl;
            }
        }
    }

    {
        const ptrdiff_t col_stride =
            (ptrdiff_t)(MAX_SUM + 1) * (ptrdiff_t)sizeof(unsigned long);
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)cols);
        vuint64m1_t vacc = __riscv_vmv_v_x_u64m1(0, vlmax);

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
            const unsigned long *base = &prev[c][target_sum];
            vuint64m1_t v = __riscv_vlse64_v_u64m1(base, col_stride, vl);
            vacc = __riscv_vadd_vv_u64m1(vacc, v, vl);
            c += (int)vl;
        }

        __riscv_vsetvl_e64m1(vlmax);
        vuint64m1_t red =
            __riscv_vredsum_vs_u64m1_u64m1(vacc, __riscv_vmv_v_x_u64m1(0, vlmax), vlmax);
        return (unsigned long long)__riscv_vmv_x_s_u64m1_u64(red);
    }
}
