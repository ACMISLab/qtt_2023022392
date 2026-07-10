/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6028
 * Dataset record id: teacher::codenet_32a99940b686193a_variant_b::whitelist_strict_v1
 * sample_id: codenet_32a99940b686193a_variant_b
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
void accumulate_divisor_neighbors(const int *matrix, int rows, int cols, int *out) {
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int rr = (r > 0) ? (r - 1) : r;
            int rr_end = (r + 1 < rows) ? (r + 1) : r;

            while (rr <= rr_end) {
                int cc = (c > 0) ? (c - 1) : c;
                int cc_end = (c + 1 < cols) ? (c + 1) : c;

                while (cc <= cc_end) {
                    int idx = rr * cols + cc;
                    unsigned int n = matrix[idx] < 0
                        ? (unsigned int)(-(long long)matrix[idx])
                        : (unsigned int)matrix[idx];

                    if (n > 0U) {
                        unsigned int rem = n;
                        int divisor_count = 1;
                        unsigned int i = 2U;

                        while (i <= rem / i) {
                            int prime_exponent = 0;
                            while (rem % i == 0U) {
                                prime_exponent++;
                                rem /= i;
                            }
                            if (prime_exponent > 0) {
                                divisor_count *= (prime_exponent + 1);
                            }
                            i++;
                        }
                        if (rem > 1U) {
                            divisor_count *= 2;
                        }
                        sum += divisor_count;
                    }

                    cc++;
                }
                rr++;
            }

            out[r * cols + c] = sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_divisor_neighbors(const int *matrix, int rows, int cols, int *out)
{
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return;
    }

    size_t total = (size_t)rows * (size_t)cols;
    if (cols != 0 && total / (size_t)cols != (size_t)rows) {
        return;
    }
    if (total > (SIZE_MAX / sizeof(int))) {
        return;
    }

    int *div = (int *)malloc(total * sizeof(int));
    if (!div) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int sum = 0;
                int rr = (r > 0) ? (r - 1) : r;
                int rr_end = (r + 1 < rows) ? (r + 1) : r;

                while (rr <= rr_end) {
                    int cc = (c > 0) ? (c - 1) : c;
                    int cc_end = (c + 1 < cols) ? (c + 1) : c;

                    while (cc <= cc_end) {
                        int idx = rr * cols + cc;
                        int m = matrix[idx];
                        unsigned int n = (m < 0) ? (unsigned int)(-(long long)m) : (unsigned int)m;

                        if (n > 0U) {
                            unsigned int rem = n;
                            int divisor_count = 1;
                            unsigned int i = 2U;

                            while (i <= rem / i) {
                                int prime_exponent = 0;
                                while (rem % i == 0U) {
                                    prime_exponent++;
                                    rem /= i;
                                }
                                if (prime_exponent > 0) {
                                    divisor_count *= (prime_exponent + 1);
                                }
                                i++;
                            }
                            if (rem > 1U) {
                                divisor_count *= 2;
                            }
                            sum += divisor_count;
                        }

                        cc++;
                    }
                    rr++;
                }

                out[r * cols + c] = sum;
            }
        }
        return;
    }

    for (size_t idx = 0; idx < total; idx++) {
        int m = matrix[idx];
        unsigned int n = (m < 0) ? (unsigned int)(-(long long)m) : (unsigned int)m;
        if (n == 0U) {
            div[idx] = 0;
            continue;
        }

        unsigned int rem = n;
        int divisor_count = 1;
        unsigned int i = 2U;
        while (i <= rem / i) {
            int prime_exponent = 0;
            while ((rem % i) == 0U) {
                prime_exponent++;
                rem /= i;
            }
            if (prime_exponent > 0) {
                divisor_count *= (prime_exponent + 1);
            }
            i++;
        }
        if (rem > 1U) {
            divisor_count *= 2;
        }
        div[idx] = divisor_count;
    }

    if (rows == 1) {
        if (cols == 1) {
            out[0] = div[0];
        } else if (cols == 2) {
            int a = div[0];
            int b = div[1];
            out[0] = a + b;
            out[1] = a + b;
        } else {
            out[0] = div[0] + div[1];
            out[cols - 1] = div[cols - 2] + div[cols - 1];
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                const int32_t *row0 = (const int32_t *)div;
                vint32m1_t vleft = __riscv_vle32_v_i32m1(row0 + (c - 1), vl);
                vint32m1_t vm = __riscv_vle32_v_i32m1(row0 + c, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(row0 + (c + 1), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vleft, vm, vl), vright, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out + c), vsum, vl);
                c += (int)vl;
            }
        }
        free(div);
        return;
    }

    if (cols == 1) {
        for (int r = 0; r < rows; r++) {
            int sum = 0;
            int rr = (r > 0) ? (r - 1) : r;
            int rr_end = (r + 1 < rows) ? (r + 1) : r;
            while (rr <= rr_end) {
                sum += div[rr * cols];
                rr++;
            }
            out[r * cols] = sum;
        }
        free(div);
        return;
    }

    if (cols == 2) {
        for (int r = 0; r < rows; r++) {
            int rr = (r > 0) ? (r - 1) : r;
            int rr_end = (r + 1 < rows) ? (r + 1) : r;
            int sum0 = 0;
            int sum1 = 0;
            while (rr <= rr_end) {
                const int *rowp = div + rr * cols;
                int a = rowp[0];
                int b = rowp[1];
                sum0 += a + b;
                sum1 += a + b;
                rr++;
            }
            out[r * cols + 0] = sum0;
            out[r * cols + 1] = sum1;
        }
        free(div);
        return;
    }

    for (int r = 0; r < rows; r++) {
        int rr_start, rr_end;
        if (r == 0) {
            rr_start = 0;
            rr_end = 1;
        } else if (r == rows - 1) {
            rr_start = rows - 2;
            rr_end = rows - 1;
        } else {
            rr_start = r - 1;
            rr_end = r + 1;
        }

        for (int edge = 0; edge < 2; edge++) {
            int c_edge = (edge == 0) ? 0 : (cols - 1);
            if (edge == 1 && c_edge == 0) {
                continue;
            }

            int sum = 0;
            int cc = (c_edge > 0) ? (c_edge - 1) : c_edge;
            int cc_end = (c_edge + 1 < cols) ? (c_edge + 1) : c_edge;

            for (int rr = rr_start; rr <= rr_end; rr++) {
                const int *rowp = div + rr * cols;
                for (int k = cc; k <= cc_end; k++) {
                    sum += rowp[k];
                }
            }
            out[r * cols + c_edge] = sum;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = rr_start; rr <= rr_end; rr++) {
                const int32_t *rowp = (const int32_t *)(div + rr * cols);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(rowp + (c - 1), vl);
                vint32m1_t vm = __riscv_vle32_v_i32m1(rowp + c, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(rowp + (c + 1), vl);
                vint32m1_t vrow = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vleft, vm, vl), vright, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(out + (size_t)r * (size_t)cols + (size_t)c), vsum, vl);
            c += (int)vl;
        }
    }

    free(div);
}
