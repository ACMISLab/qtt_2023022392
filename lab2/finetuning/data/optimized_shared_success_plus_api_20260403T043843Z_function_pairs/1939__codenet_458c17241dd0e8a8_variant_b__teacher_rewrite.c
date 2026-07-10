/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1939
 * Dataset record id: teacher::codenet_458c17241dd0e8a8_variant_b::grounded_direct_v1
 * sample_id: codenet_458c17241dd0e8a8_variant_b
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
void prime_neighborhood_counts(const int *matrix, int rows, int cols, int in_stride, int *counts, int out_stride)
{
    if (matrix == 0 || counts == 0 || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int *row_ptr = matrix + rr * in_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = row_ptr[cc];
                    unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;

                    int is_prime = 1;
                    if (x < 2U) {
                        is_prime = 0;
                    } else if ((x & 1U) == 0U && x != 2U) {
                        is_prime = 0;
                    } else {
                        for (unsigned int d = 3U; (unsigned long long)d * (unsigned long long)d <= (unsigned long long)x; d += 2U) {
                            if (x % d == 0U) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }

                    sum += is_prime;
                }
            }

            counts[r * out_stride + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighborhood_counts(const int *matrix, int rows, int cols, int in_stride, int *counts, int out_stride)
{
    if (matrix == 0 || counts == 0 || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int top[cols];
        int mid[cols];
        int bot[cols];
        int *bufs[3] = {top, mid, bot};

        for (int k = 0; k < 3; ++k) {
            int rr = r + k - 1;
            int *dst = bufs[k];
            if (rr < 0 || rr >= rows) {
                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + c), v0, vl);
                    c += (int)vl;
                }
                continue;
            }

            const int *src = matrix + rr * in_stride;
            for (int c = 0; c < cols; ++c) {
                int v = src[c];
                unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;

                int is_prime = 1;
                if (x < 2U) {
                    is_prime = 0;
                } else if ((x & 1U) == 0U && x != 2U) {
                    is_prime = 0;
                } else {
                    for (unsigned int d = 3U; (unsigned long long)d * (unsigned long long)d <= (unsigned long long)x; d += 2U) {
                        if (x % d == 0U) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
                dst[c] = is_prime;
            }
        }

        int *out_row = counts + r * out_stride;

        if (cols == 1) {
            out_row[0] = top[0] + mid[0] + bot[0];
            continue;
        }

        out_row[0] = top[0] + mid[0] + bot[0] + top[1] + mid[1] + bot[1];

        if (cols > 2) {
            int c = 1;
            int rem = cols - 2;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

                vint32m1_t t0 = __riscv_vle32_v_i32m1((const int32_t *)(top + c - 1), vl);
                vint32m1_t t1 = __riscv_vle32_v_i32m1((const int32_t *)(top + c), vl);
                vint32m1_t t2 = __riscv_vle32_v_i32m1((const int32_t *)(top + c + 1), vl);

                vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
                vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);
                vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(bot + c - 1), vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(bot + c), vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(bot + c + 1), vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), sum, vl);

                c += (int)vl;
                rem -= (int)vl;
            }
        }

        out_row[cols - 1] = top[cols - 2] + mid[cols - 2] + bot[cols - 2]
                          + top[cols - 1] + mid[cols - 1] + bot[cols - 1];
    }
}
