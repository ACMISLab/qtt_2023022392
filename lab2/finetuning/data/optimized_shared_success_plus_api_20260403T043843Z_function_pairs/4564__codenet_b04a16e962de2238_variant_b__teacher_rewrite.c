/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4564
 * Dataset record id: teacher::codenet_b04a16e962de2238_variant_b::grounded_direct_v1
 * sample_id: codenet_b04a16e962de2238_variant_b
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
int build_prime_heatmap(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = (br + 2 < rows) ? (br + 2) : rows;
        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = (bc + 2 < cols) ? (bc + 2) : cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int score = 0;
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    for (int rr = r0; rr <= r1; ++rr) {
                        for (int cc = c0; cc <= c1; ++cc) {
                            int v = input[rr][cc];
                            if (v > 1) {
                                int is_prime = 1;
                                for (int d = 2; d <= v / d; ++d) {
                                    if (v % d == 0) {
                                        is_prime = 0;
                                        break;
                                    }
                                }
                                if (is_prime) {
                                    score += (rr == r && cc == c) ? 2 : 1;
                                }
                            }
                        }
                    }

                    output[r][c] = score;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_heatmap(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    int prime[rows][cols];

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = input[r][c];
            int is_prime = 0;
            if (v > 1) {
                is_prime = 1;
                for (int d = 2; d <= v / d; ++d) {
                    if (v % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
            prime[r][c] = is_prime;
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                int score = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        score += prime[rr][cc];
                    }
                }
                output[r][c] = score + prime[r][c];
            }
            continue;
        }

        int *prow_prev = (int *)&prime[r - 1][0];
        int *prow = (int *)&prime[r][0];
        int *prow_next = (int *)&prime[r + 1][0];
        int *outrow = (int *)&output[r][0];

        {
            int score = prow_prev[0] + prow_prev[1]
                      + prow[0] + prow[1]
                      + prow_next[0] + prow_next[1]
                      + prow[0];
            outrow[0] = score;
        }

        for (int c = 1; c < cols - 1;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t t0 = __riscv_vle32_v_i32m1((const int32_t *)(prow_prev + (c - 1)), vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1((const int32_t *)(prow_prev + c), vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1((const int32_t *)(prow_prev + (c + 1)), vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(prow + (c - 1)), vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(prow + c), vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(prow + (c + 1)), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(prow_next + (c - 1)), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(prow_next + c), vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(prow_next + (c + 1)), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);

            __riscv_vse32_v_i32m1((int32_t *)(outrow + c), sum, vl);
            c += (int)vl;
        }

        {
            int c = cols - 1;
            int score = prow_prev[c - 1] + prow_prev[c]
                      + prow[c - 1] + prow[c]
                      + prow_next[c - 1] + prow_next[c]
                      + prow[c];
            outrow[c] = score;
        }
    }

    return 0;
}
