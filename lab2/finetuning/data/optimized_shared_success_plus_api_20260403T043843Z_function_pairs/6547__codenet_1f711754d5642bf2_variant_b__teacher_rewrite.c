/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6547
 * Dataset record id: teacher::codenet_1f711754d5642bf2_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1f711754d5642bf2_variant_b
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
int check_unused_block_score(const int *used, const int *a, int n,
                             const int *matrix, int rows, int cols, int stride, int block_size) {
    int ss = 0;
    int found = 0;

    if (!used || !a || !matrix || n <= 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        if (used[i] == 0) {
            ss = a[i];
            found = 1;
            break;
        }
    }

    if (!found || ss == 0) {
        return 1;
    }

    if (block_size <= 0) {
        block_size = 1;
    }

    long long key = (long long)ss;
    if (key < 0) {
        key = -key;
    }

    int anchor_r = (int)(key % rows);
    int anchor_c = (int)((key / rows) % cols);
    int anchor_val = matrix[anchor_r * stride + anchor_c];

    long long best_sum = 0;
    long long anchor_block_sum = 0;
    int have_best = 0;
    int have_anchor_block = 0;

    for (int r0 = 0; r0 < rows; r0 += block_size) {
        int r_end = r0 + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int c0 = 0; c0 < cols; c0 += block_size) {
            int c_end = c0 + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            long long sum = 0;
            for (int r = r0; r < r_end; ++r) {
                const int *row_ptr = matrix + r * stride;
                for (int c = c0; c < c_end; ++c) {
                    int diff = row_ptr[c] - anchor_val;
                    if (diff < 0) {
                        diff = -diff;
                    }
                    sum += (long long)diff;
                }
            }

            if (!have_best || sum < best_sum) {
                best_sum = sum;
                have_best = 1;
            }

            if (anchor_r >= r0 && anchor_r < r_end && anchor_c >= c0 && anchor_c < c_end) {
                anchor_block_sum = sum;
                have_anchor_block = 1;
            }
        }
    }

    if (!have_best || !have_anchor_block) {
        return 0;
    }

    return anchor_block_sum <= best_sum + (key % 5);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_unused_block_score(const int *used, const int *a, int n, const int *matrix, int rows, int cols, int stride, int block_size)
{
    int ss = 0;
    int found = 0;

    if (!used || !a || !matrix || n <= 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        if (used[i] == 0) {
            ss = a[i];
            found = 1;
            break;
        }
    }

    if (!found || ss == 0) {
        return 1;
    }

    if (block_size <= 0) {
        block_size = 1;
    }

    long long key = (long long)ss;
    if (key < 0) {
        key = -key;
    }

    int anchor_r = (int)(key % rows);
    int anchor_c = (int)((key / rows) % cols);
    int anchor_val = matrix[anchor_r * stride + anchor_c];

    long long best_sum = 0;
    long long anchor_block_sum = 0;
    int have_best = 0;
    int have_anchor_block = 0;

    for (int r0 = 0; r0 < rows; r0 += block_size) {
        int r_end = r0 + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int c0 = 0; c0 < cols; c0 += block_size) {
            int c_end = c0 + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            const int len = c_end - c0;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int r = r0; r < r_end; ++r) {
                const int *row_ptr = matrix + r * stride + c0;
                int processed = 0;
                while (processed < len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len - processed));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + processed, vl);
                    vint32m1_t vdiff = __riscv_vsub_vx_i32m1(v, anchor_val, vl);
                    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                    vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, vl), mneg, vl);
                    vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vabs, 0, vl);
                    vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, v64, vl);
                    processed += (int)vl;
                }
            }

            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
            int64_t block_sum = 0;
            __riscv_vse64_v_i64m1(&block_sum, red, 1);
            long long sum = (long long)block_sum;

            if (!have_best || sum < best_sum) {
                best_sum = sum;
                have_best = 1;
            }

            if (anchor_r >= r0 && anchor_r < r_end && anchor_c >= c0 && anchor_c < c_end) {
                anchor_block_sum = sum;
                have_anchor_block = 1;
            }
        }
    }

    if (!have_best || !have_anchor_block) {
        return 0;
    }

    return anchor_block_sum <= best_sum + (key % 5);
}
