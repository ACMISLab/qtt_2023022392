/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1776
 * Dataset record id: teacher::codenet_3f7f68eb66ae318c_variant_b::grounded_direct_v1
 * sample_id: codenet_3f7f68eb66ae318c_variant_b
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
int matrix_block_partition_score(int *mat, int rows, int cols, int stride, int block_h, int block_w)
{
    int total_score = 0;
    if (mat == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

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

            long long pivot_sum = 0;
            int pivot_count = 0;
            for (int r = br; r < r_end; ++r) {
                int base = r * stride;
                for (int c = bc; c < c_end; ++c) {
                    pivot_sum += mat[base + c];
                    pivot_count++;
                }
            }

            int pivot = pivot_count > 0 ? (int)(pivot_sum / pivot_count) : 0;

            for (int r = br; r < r_end; ++r) {
                int base = r * stride;
                int i = bc;
                int j = c_end - 1;

                while (1) {
                    while (i < c_end && mat[base + i] < pivot) {
                        i++;
                    }
                    while (j >= bc && mat[base + j] > pivot) {
                        j--;
                    }
                    if (i >= j) {
                        break;
                    }

                    int tmp = mat[base + i];
                    mat[base + i] = mat[base + j];
                    mat[base + j] = tmp;
                    i++;
                    j--;
                }

                int left_sum = 0;
                int right_sum = 0;
                int c = bc;
                while (c <= j) {
                    left_sum += mat[base + c];
                    c++;
                }
                while (c < c_end) {
                    right_sum += mat[base + c];
                    c++;
                }

                int diff = left_sum - right_sum;
                if (diff < 0) {
                    diff = -diff;
                }
                total_score += diff;
            }
        }
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_block_partition_score(int *mat, int rows, int cols, int stride, int block_h, int block_w)
{
    int total_score = 0;
    if (mat == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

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

            long long pivot_sum = 0;
            int len = c_end - bc;
            int pivot_count = (r_end - br) * len;
            for (int r = br; r < r_end; ++r) {
                const int32_t *row = (const int32_t *)(mat + r * stride + bc);
                int processed = 0;
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
                while (processed < len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len - processed));
                    vint32m1_t v32 = __riscv_vle32_v_i32m1(row + processed, vl);
                    vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);
                    vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, v64, vl);
                    processed += (int)vl;
                }
                vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
                int64_t row_sum = 0;
                __riscv_vse64_v_i64m1(&row_sum, red, 1);
                pivot_sum += (long long)row_sum;
            }

            int pivot = pivot_count > 0 ? (int)(pivot_sum / pivot_count) : 0;

            for (int r = br; r < r_end; ++r) {
                int base = r * stride;
                int i = bc;
                int j = c_end - 1;

                while (1) {
                    while (i < c_end && mat[base + i] < pivot) {
                        i++;
                    }
                    while (j >= bc && mat[base + j] > pivot) {
                        j--;
                    }
                    if (i >= j) {
                        break;
                    }

                    int tmp = mat[base + i];
                    mat[base + i] = mat[base + j];
                    mat[base + j] = tmp;
                    i++;
                    j--;
                }

                int left_sum = 0;
                int right_sum = 0;
                int left_len = j - bc + 1;
                if (left_len > 0) {
                    const int32_t *ptr = (const int32_t *)(mat + base + bc);
                    int processed = 0;
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)left_len);
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                    while (processed < left_len) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(left_len - processed));
                        vint32m1_t v = __riscv_vle32_v_i32m1(ptr + processed, vl);
                        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
                        processed += (int)vl;
                    }
                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
                    __riscv_vse32_v_i32m1(&left_sum, red, 1);
                }

                int right_start = j + 1;
                if (right_start < bc) {
                    right_start = bc;
                }
                int right_len = c_end - right_start;
                if (right_len > 0) {
                    const int32_t *ptr = (const int32_t *)(mat + base + right_start);
                    int processed = 0;
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)right_len);
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                    while (processed < right_len) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(right_len - processed));
                        vint32m1_t v = __riscv_vle32_v_i32m1(ptr + processed, vl);
                        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
                        processed += (int)vl;
                    }
                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
                    __riscv_vse32_v_i32m1(&right_sum, red, 1);
                }

                int diff = left_sum - right_sum;
                if (diff < 0) {
                    diff = -diff;
                }
                total_score += diff;
            }
        }
    }

    return total_score;
}
