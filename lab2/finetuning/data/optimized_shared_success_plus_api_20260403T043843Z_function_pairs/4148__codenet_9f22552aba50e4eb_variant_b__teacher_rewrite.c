/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4148
 * Dataset record id: teacher::codenet_9f22552aba50e4eb_variant_b::grounded_direct_v1
 * sample_id: codenet_9f22552aba50e4eb_variant_b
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
void compute_neighborhood_abundance(const unsigned int *matrix, int rows, int cols, long long *out) {
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int r_begin = (r > 0) ? (r - 1) : r;
        int r_end = (r + 1 < rows) ? (r + 1) : r;

        for (int c = 0; c < cols; ++c) {
            int c_begin = (c > 0) ? (c - 1) : c;
            int c_end = (c + 1 < cols) ? (c + 1) : c;
            long long neighborhood_score = 0;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                const unsigned int *row_ptr = matrix + rr * cols;
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    unsigned int n = row_ptr[cc];
                    unsigned long long proper_sum = 0;

                    if (n > 1U) {
                        proper_sum = 1U;
                        for (unsigned int d = 2U; d <= n / d; ++d) {
                            if (n % d == 0U) {
                                proper_sum += d;
                                unsigned int q = n / d;
                                if (q != d) {
                                    proper_sum += q;
                                }
                            }
                        }
                    }

                    neighborhood_score += (long long)proper_sum - (long long)n;
                }
            }

            out[r * cols + c] = neighborhood_score;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_neighborhood_abundance(const unsigned int *matrix, int rows, int cols, long long *out)
{
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return;
    }

    int64_t hsum_rows[3][cols];
    int64_t delta_buf[cols];

    int computed = -1;
    int initial = (rows > 1) ? 1 : 0;
    for (int rr = 0; rr <= initial; ++rr) {
        size_t row_off = (size_t)rr * (size_t)cols;
        for (int c = 0; c < cols; ++c) {
            unsigned int n = matrix[row_off + (size_t)c];
            unsigned long long proper_sum = 0ULL;

            if (n > 1U) {
                proper_sum = 1ULL;
                for (unsigned int d = 2U; d <= n / d; ++d) {
                    if (n % d == 0U) {
                        proper_sum += (unsigned long long)d;
                        unsigned int q = n / d;
                        if (q != d) {
                            proper_sum += (unsigned long long)q;
                        }
                    }
                }
            }

            delta_buf[c] = (int64_t)((long long)proper_sum - (long long)n);
        }

        int64_t *hdst = hsum_rows[rr % 3];
        if (cols == 1) {
            hdst[0] = delta_buf[0];
        } else {
            hdst[0] = delta_buf[0] + delta_buf[1];
            if (cols > 2) {
                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - c));
                    vint64m1_t vleft = __riscv_vle64_v_i64m1(&delta_buf[c - 1], vl);
                    vint64m1_t vmid = __riscv_vle64_v_i64m1(&delta_buf[c], vl);
                    vint64m1_t vright = __riscv_vle64_v_i64m1(&delta_buf[c + 1], vl);
                    vint64m1_t vsum = __riscv_vadd_vv_i64m1(vleft, vmid, vl);
                    vsum = __riscv_vadd_vv_i64m1(vsum, vright, vl);
                    __riscv_vse64_v_i64m1(&hdst[c], vsum, vl);
                    c += (int)vl;
                }
            }
            hdst[cols - 1] = delta_buf[cols - 2] + delta_buf[cols - 1];
        }

        computed = rr;
    }

    for (int r = 0; r < rows; ++r) {
        int need = r + 1;
        if (need < rows && computed < need) {
            size_t row_off = (size_t)need * (size_t)cols;
            for (int c = 0; c < cols; ++c) {
                unsigned int n = matrix[row_off + (size_t)c];
                unsigned long long proper_sum = 0ULL;

                if (n > 1U) {
                    proper_sum = 1ULL;
                    for (unsigned int d = 2U; d <= n / d; ++d) {
                        if (n % d == 0U) {
                            proper_sum += (unsigned long long)d;
                            unsigned int q = n / d;
                            if (q != d) {
                                proper_sum += (unsigned long long)q;
                            }
                        }
                    }
                }

                delta_buf[c] = (int64_t)((long long)proper_sum - (long long)n);
            }

            int64_t *hdst = hsum_rows[need % 3];
            if (cols == 1) {
                hdst[0] = delta_buf[0];
            } else {
                hdst[0] = delta_buf[0] + delta_buf[1];
                if (cols > 2) {
                    int c = 1;
                    while (c < cols - 1) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - c));
                        vint64m1_t vleft = __riscv_vle64_v_i64m1(&delta_buf[c - 1], vl);
                        vint64m1_t vmid = __riscv_vle64_v_i64m1(&delta_buf[c], vl);
                        vint64m1_t vright = __riscv_vle64_v_i64m1(&delta_buf[c + 1], vl);
                        vint64m1_t vsum = __riscv_vadd_vv_i64m1(vleft, vmid, vl);
                        vsum = __riscv_vadd_vv_i64m1(vsum, vright, vl);
                        __riscv_vse64_v_i64m1(&hdst[c], vsum, vl);
                        c += (int)vl;
                    }
                }
                hdst[cols - 1] = delta_buf[cols - 2] + delta_buf[cols - 1];
            }

            computed = need;
        }

        int r_begin = (r > 0) ? (r - 1) : r;
        int r_end = (r + 1 < rows) ? (r + 1) : r;
        long long *out_row = out + (size_t)r * (size_t)cols;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
            vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);
            for (int rr = r_begin; rr <= r_end; ++rr) {
                const int64_t *src = hsum_rows[rr % 3];
                vint64m1_t v = __riscv_vle64_v_i64m1(&src[c], vl);
                vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);
            }
            __riscv_vse64_v_i64m1((int64_t *)&out_row[c], vacc, vl);
            c += (int)vl;
        }
    }
}
