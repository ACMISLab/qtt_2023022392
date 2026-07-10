/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1911
 * Dataset record id: teacher::codenet_446fc6db33e8459d_variant_b::grounded_direct_v1
 * sample_id: codenet_446fc6db33e8459d_variant_b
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
int accumulate_blocks_and_encode_checksum(const int *matrix, int rows, int cols,
                                          int block_h, int block_w,
                                          int *block_sums,
                                          int *checksum_digits, int max_digits)
{
    if (!matrix || !checksum_digits || rows <= 0 || cols <= 0 ||
        block_h <= 0 || block_w <= 0 || max_digits <= 0) {
        return 0;
    }

    unsigned long long checksum = 0;
    int block_index = 0;
    int br = 0;

    while (br < rows) {
        int bc = 0;
        int r_stop = br + block_h;
        if (r_stop > rows) {
            r_stop = rows;
        }

        while (bc < cols) {
            int c_stop = bc + block_w;
            if (c_stop > cols) {
                c_stop = cols;
            }

            long long block_total = 0;
            int r = br;
            while (r < r_stop) {
                int c = bc;
                while (c < c_stop) {
                    int center_idx = r * cols + c;
                    int neighborhood_sum = matrix[center_idx];

                    if (r > 0) {
                        neighborhood_sum += matrix[(r - 1) * cols + c];
                    }
                    if (r + 1 < rows) {
                        neighborhood_sum += matrix[(r + 1) * cols + c];
                    }
                    if (c > 0) {
                        neighborhood_sum += matrix[r * cols + (c - 1)];
                    }
                    if (c + 1 < cols) {
                        neighborhood_sum += matrix[r * cols + (c + 1)];
                    }

                    block_total += neighborhood_sum;
                    c++;
                }
                r++;
            }

            if (block_sums) {
                block_sums[block_index] = (int)block_total;
            }

            if (block_total >= 0) {
                checksum += (unsigned long long)block_total;
            } else {
                checksum += (unsigned long long)(-block_total);
            }

            block_index++;
            bc += block_w;
        }

        br += block_h;
    }

    if (checksum == 0) {
        checksum_digits[0] = 0;
        return 1;
    }

    int digit_count = 0;
    while (checksum > 0 && digit_count < max_digits) {
        checksum_digits[digit_count] = (int)(checksum % 10ULL);
        checksum /= 10ULL;
        digit_count++;
    }

    return digit_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_blocks_and_encode_checksum(const int *matrix, int rows, int cols, int block_h, int block_w, int *block_sums, int *checksum_digits, int max_digits)
{
    if (!matrix || !checksum_digits || rows <= 0 || cols <= 0 ||
        block_h <= 0 || block_w <= 0 || max_digits <= 0) {
        return 0;
    }

    const int32_t *mat32 = (const int32_t *)matrix;
    unsigned long long checksum = 0;
    int block_index = 0;
    int br = 0;

    while (br < rows) {
        int bc = 0;
        int r_stop = br + block_h;
        if (r_stop > rows) {
            r_stop = rows;
        }

        while (bc < cols) {
            int c_stop = bc + block_w;
            if (c_stop > cols) {
                c_stop = cols;
            }

            long long block_total = 0;
            int vec_start = bc;
            if (vec_start < 1) {
                vec_start = 1;
            }
            int vec_end = c_stop;
            if (vec_end > cols - 1) {
                vec_end = cols - 1;
            }

            int interior_len = vec_end - vec_start;
            size_t vl = 1;
            int vl_i = 1;
            int interior_vec_len = 0;
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, 1);
            if (interior_len > 0) {
                vl = __riscv_vsetvl_e32m1((size_t)interior_len);
                vl_i = (int)vl;
                interior_vec_len = interior_len - (interior_len % vl_i);
                vacc = __riscv_vmv_v_x_i64m2(0, vl);
            }
            int r = br;
            while (r < r_stop) {
                int row_base = r * cols;
                const int32_t *row_ptr = mat32 + row_base;

                if (bc == 0 && c_stop > 0) {
                    int c = 0;
                    int neighborhood_sum = matrix[row_base + c];
                    if (r > 0) {
                        neighborhood_sum += matrix[(r - 1) * cols + c];
                    }
                    if (r + 1 < rows) {
                        neighborhood_sum += matrix[(r + 1) * cols + c];
                    }
                    if (c + 1 < cols) {
                        neighborhood_sum += matrix[row_base + (c + 1)];
                    }
                    block_total += neighborhood_sum;
                }

                if (c_stop == cols && cols > 1) {
                    int c = cols - 1;
                    int neighborhood_sum = matrix[row_base + c];
                    if (r > 0) {
                        neighborhood_sum += matrix[(r - 1) * cols + c];
                    }
                    if (r + 1 < rows) {
                        neighborhood_sum += matrix[(r + 1) * cols + c];
                    }
                    if (c > 0) {
                        neighborhood_sum += matrix[row_base + (c - 1)];
                    }
                    block_total += neighborhood_sum;
                }

                if (interior_vec_len > 0) {
                    const int32_t *up_ptr = (r > 0) ? (mat32 + (r - 1) * cols) : (const int32_t *)0;
                    const int32_t *down_ptr = (r + 1 < rows) ? (mat32 + (r + 1) * cols) : (const int32_t *)0;
                    int c = vec_start;
                    int c_vec_stop = vec_start + interior_vec_len;
                    while (c < c_vec_stop) {
                        vint32m1_t sum_vec = __riscv_vle32_v_i32m1(row_ptr + c, vl);

                        if (up_ptr) {
                            sum_vec =
                                __riscv_vadd_vv_i32m1(sum_vec, __riscv_vle32_v_i32m1(up_ptr + c, vl), vl);
                        }
                        if (down_ptr) {
                            sum_vec =
                                __riscv_vadd_vv_i32m1(sum_vec, __riscv_vle32_v_i32m1(down_ptr + c, vl), vl);
                        }

                        sum_vec = __riscv_vadd_vv_i32m1(sum_vec, __riscv_vle32_v_i32m1(row_ptr + (c - 1), vl), vl);
                        sum_vec = __riscv_vadd_vv_i32m1(sum_vec, __riscv_vle32_v_i32m1(row_ptr + (c + 1), vl), vl);

                        vacc =
                            __riscv_vadd_vv_i64m2(vacc, __riscv_vwadd_vx_i64m2(sum_vec, 0, vl), vl);

                        c += vl_i;
                    }
                }

                for (int c = vec_start + interior_vec_len; c < vec_end; ++c) {
                    int center_idx = row_base + c;
                    int neighborhood_sum = matrix[center_idx];

                    if (r > 0) {
                        neighborhood_sum += matrix[(r - 1) * cols + c];
                    }
                    if (r + 1 < rows) {
                        neighborhood_sum += matrix[(r + 1) * cols + c];
                    }

                    neighborhood_sum += matrix[row_base + (c - 1)];
                    neighborhood_sum += matrix[row_base + (c + 1)];
                    block_total += neighborhood_sum;
                }

                r++;
            }

            if (interior_vec_len > 0) {
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                block_total += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl));
            }

            if (block_sums) {
                block_sums[block_index] = (int)block_total;
            }

            if (block_total >= 0) {
                checksum += (unsigned long long)block_total;
            } else {
                checksum += (unsigned long long)(-block_total);
            }

            block_index++;
            bc += block_w;
        }

        br += block_h;
    }

    if (checksum == 0) {
        checksum_digits[0] = 0;
        return 1;
    }

    int digit_count = 0;
    while (checksum > 0 && digit_count < max_digits) {
        checksum_digits[digit_count] = (int)(checksum % 10ULL);
        checksum /= 10ULL;
        digit_count++;
    }

    return digit_count;
}
