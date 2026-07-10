/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4810
 * Dataset record id: teacher::codenet_bb873243b87cba73_variant_b::grounded_direct_v1
 * sample_id: codenet_bb873243b87cba73_variant_b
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
int find_matrix_block_divisor(const int *matrix, int rows, int cols, int block_h, int block_w, int threshold) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || threshold <= 0) {
        return -1;
    }

    long long max_block_sum = 0;
    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            long long block_sum = 0;
            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int v = matrix[row_base + c];
                    block_sum += (v >= 0) ? v : -v;
                }
            }

            if (block_sum > max_block_sum) {
                max_block_sum = block_sum;
            }
        }
    }

    if (max_block_sum == 0) {
        return 1;
    }

    long long left = 1;
    long long right = max_block_sum;

    while (left < right) {
        long long mid = left + (right - left) / 2;
        long long used = 0;
        int exceeded = 0;

        for (int br = 0; br < rows && !exceeded; br += block_h) {
            int r_end = br + block_h;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += block_w) {
                int c_end = bc + block_w;
                if (c_end > cols) {
                    c_end = cols;
                }

                long long block_sum = 0;
                for (int r = br; r < r_end; ++r) {
                    int row_base = r * cols;
                    for (int c = bc; c < c_end; ++c) {
                        int v = matrix[row_base + c];
                        block_sum += (v >= 0) ? v : -v;
                    }
                }

                used += (block_sum + mid - 1) / mid;
                if (used > threshold) {
                    exceeded = 1;
                    break;
                }
            }
        }

        if (!exceeded) {
            right = mid;
        } else {
            left = mid + 1;
        }
    }

    if (left > 2147483647LL) {
        return -1;
    }
    return (int)left;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_matrix_block_divisor(const int *matrix, int rows, int cols, int block_h, int block_w, int threshold) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || threshold <= 0) {
        return -1;
    }

    long long max_block_sum = 0;
    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int bw = c_end - bc;
            size_t vl = __riscv_vsetvl_e32m1((size_t)bw);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);
            long long tail_sum = 0;

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                const int *row = matrix + row_base + bc;
                int c = 0;
                while (c + (int)vl <= bw) {
                    vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                    vint32m1_t vsign = __riscv_vsra_vx_i32m1(vv, 31, vl);
                    vint32m1_t vtmp = __riscv_vxor_vv_i32m1(vv, vsign, vl);
                    vint32m1_t vabs = __riscv_vsub_vv_i32m1(vtmp, vsign, vl);
                    vint64m2_t vabs64 = __riscv_vwadd_vx_i64m2(vabs, 0, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vabs64, vl);
                    c += (int)vl;
                }
                for (; c < bw; ++c) {
                    int v = row[c];
                    tail_sum += (v >= 0) ? v : -v;
                }
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
            long vec_sum = 0;
            size_t vl1 = __riscv_vsetvl_e64m1(1);
            __riscv_vse64_v_i64m1(&vec_sum, vred, vl1);

            long long block_sum = (long long)vec_sum + tail_sum;
            if (block_sum > max_block_sum) {
                max_block_sum = block_sum;
            }
        }
    }

    if (max_block_sum == 0) {
        return 1;
    }

    long long left = 1;
    long long right = max_block_sum;

    while (left < right) {
        long long mid = left + (right - left) / 2;
        long long used = 0;
        int exceeded = 0;

        for (int br = 0; br < rows && !exceeded; br += block_h) {
            int r_end = br + block_h;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += block_w) {
                int c_end = bc + block_w;
                if (c_end > cols) {
                    c_end = cols;
                }

                int bw = c_end - bc;
                size_t vl = __riscv_vsetvl_e32m1((size_t)bw);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);
                long long tail_sum = 0;

                for (int r = br; r < r_end; ++r) {
                    int row_base = r * cols;
                    const int *row = matrix + row_base + bc;
                    int c = 0;
                    while (c + (int)vl <= bw) {
                        vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                        vint32m1_t vsign = __riscv_vsra_vx_i32m1(vv, 31, vl);
                        vint32m1_t vtmp = __riscv_vxor_vv_i32m1(vv, vsign, vl);
                        vint32m1_t vabs = __riscv_vsub_vv_i32m1(vtmp, vsign, vl);
                        vint64m2_t vabs64 = __riscv_vwadd_vx_i64m2(vabs, 0, vl);
                        vacc = __riscv_vadd_vv_i64m2(vacc, vabs64, vl);
                        c += (int)vl;
                    }
                    for (; c < bw; ++c) {
                        int v = row[c];
                        tail_sum += (v >= 0) ? v : -v;
                    }
                }

                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
                long vec_sum = 0;
                size_t vl1 = __riscv_vsetvl_e64m1(1);
                __riscv_vse64_v_i64m1(&vec_sum, vred, vl1);

                long long block_sum = (long long)vec_sum + tail_sum;
                used += (block_sum + mid - 1) / mid;
                if (used > threshold) {
                    exceeded = 1;
                    break;
                }
            }
        }

        if (!exceeded) {
            right = mid;
        } else {
            left = mid + 1;
        }
    }

    if (left > 2147483647LL) {
        return -1;
    }
    return (int)left;
}
