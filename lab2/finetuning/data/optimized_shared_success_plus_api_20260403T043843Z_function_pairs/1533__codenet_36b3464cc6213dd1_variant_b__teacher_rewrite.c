/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1533
 * Dataset record id: teacher::codenet_36b3464cc6213dd1_variant_b::grounded_direct_v1
 * sample_id: codenet_36b3464cc6213dd1_variant_b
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
int compute_prime_neighborhood_scores(const int *matrix, int rows, int cols, int *scores) {
    if (!matrix || !scores || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_score = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int local_count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = matrix[rr * cols + cc];
                    if (v < 2) {
                        continue;
                    }

                    int is_prime = 1;
                    for (int d = 2; d * d <= v; ++d) {
                        if (v % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }

                    local_count += is_prime;
                }
            }

            scores[r * cols + c] = local_count;
            total_score += local_count;
        }
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_prime_neighborhood_scores(const int *matrix, int rows, int cols, int *scores)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    if (!matrix || !scores || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_score = 0;

    int32_t buf0[cols + 2];
    int32_t buf1[cols + 2];
    int32_t buf2[cols + 2];

    int32_t *prev = buf0;
    int32_t *cur = buf1;
    int32_t *next = buf2;

    for (int i = 0; i < cols + 2; ++i) {
        prev[i] = 0;
    }

    cur[0] = 0;
    cur[cols + 1] = 0;
    {
        const int *rowp = matrix;
        for (int c = 0; c < cols; ++c) {
            int v = rowp[c];
            int is_prime = 1;
            if (v < 2) {
                is_prime = 0;
            } else {
                for (int d = 2; (int64_t)d * (int64_t)d <= (int64_t)v; ++d) {
                    if (v % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
            cur[c + 1] = (int32_t)is_prime;
        }
    }

    if (rows > 1) {
        next[0] = 0;
        next[cols + 1] = 0;
        const int *rowp = matrix + cols;
        for (int c = 0; c < cols; ++c) {
            int v = rowp[c];
            int is_prime = 1;
            if (v < 2) {
                is_prime = 0;
            } else {
                for (int d = 2; (int64_t)d * (int64_t)d <= (int64_t)v; ++d) {
                    if (v % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
            next[c + 1] = (int32_t)is_prime;
        }
    } else {
        for (int i = 0; i < cols + 2; ++i) {
            next[i] = 0;
        }
    }

    size_t vlacc = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlacc);

    for (int r = 0; r < rows; ++r) {
        vint32m1_t vacc = vzero;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t p0 = __riscv_vle32_v_i32m1(prev + c, vl);
            vint32m1_t p1 = __riscv_vle32_v_i32m1(prev + c + 1, vl);
            vint32m1_t p2 = __riscv_vle32_v_i32m1(prev + c + 2, vl);

            vint32m1_t c0 = __riscv_vle32_v_i32m1(cur + c, vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1(cur + c + 1, vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1(cur + c + 2, vl);

            vint32m1_t n0 = __riscv_vle32_v_i32m1(next + c, vl);
            vint32m1_t n1 = __riscv_vle32_v_i32m1(next + c + 1, vl);
            vint32m1_t n2 = __riscv_vle32_v_i32m1(next + c + 2, vl);

            sum = __riscv_vadd_vv_i32m1(sum, p0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, p1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, p2, vl);

            sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c2, vl);

            sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

            __riscv_vse32_v_i32m1((int32_t *)(scores + r * cols + c), sum, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, sum, vl);

            c += (int)vl;
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlacc);
        int32_t tmp;
        __riscv_vse32_v_i32m1(&tmp, red, 1);
        total_score += (int)tmp;

        int32_t *old_prev = prev;
        prev = cur;
        cur = next;
        next = old_prev;

        int rr = r + 2;
        if (rr < rows) {
            next[0] = 0;
            next[cols + 1] = 0;
            const int *rowp = matrix + rr * cols;
            for (int cc = 0; cc < cols; ++cc) {
                int v = rowp[cc];
                int is_prime = 1;
                if (v < 2) {
                    is_prime = 0;
                } else {
                    for (int d = 2; (int64_t)d * (int64_t)d <= (int64_t)v; ++d) {
                        if (v % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
                next[cc + 1] = (int32_t)is_prime;
            }
        } else {
            for (int i = 0; i < cols + 2; ++i) {
                next[i] = 0;
            }
        }
    }

    return total_score;
}
