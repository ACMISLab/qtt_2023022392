/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3361
 * Dataset record id: teacher::codenet_7ff97dcfd381f378_variant_b::grounded_direct_v1
 * sample_id: codenet_7ff97dcfd381f378_variant_b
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
void smooth_with_prime_neighbors(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int prime_mask[rows][cols];

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = input[r][c];
            int is_prime = (v >= 2) ? 1 : 0;
            for (int d = 2; is_prime && (long long)d * d <= (long long)v; ++d) {
                if (v % d == 0) {
                    is_prime = 0;
                }
            }
            prime_mask[r][c] = is_prime;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int cnt = 0;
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
                    if (prime_mask[rr][cc]) {
                        sum += input[rr][cc];
                        ++cnt;
                    }
                }
            }
            output[r][c] = (cnt > 0) ? (sum / cnt) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_with_prime_neighbors(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int prime_mask[rows][cols];
    int contrib[rows][cols];

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = input[r][c];
            int is_prime = (v >= 2) ? 1 : 0;
            for (int d = 2; is_prime && (long long)d * d <= (long long)v; ++d) {
                if (v % d == 0) {
                    is_prime = 0;
                }
            }
            prime_mask[r][c] = is_prime;
            contrib[r][c] = is_prime ? v : 0;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int cnt = 0;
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
                        if (prime_mask[rr][cc]) {
                            sum += input[rr][cc];
                            ++cnt;
                        }
                    }
                }
                output[r][c] = (cnt > 0) ? (sum / cnt) : 0;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }
            int sum = 0;
            int cnt = 0;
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
                    if (prime_mask[rr][cc]) {
                        sum += input[rr][cc];
                        ++cnt;
                    }
                }
            }
            output[r][c] = (cnt > 0) ? (sum / cnt) : 0;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t s00 = __riscv_vle32_v_i32m1((const int32_t *)&contrib[r - 1][c - 1], vl);
            vint32m1_t s01 = __riscv_vle32_v_i32m1((const int32_t *)&contrib[r - 1][c], vl);
            vint32m1_t s02 = __riscv_vle32_v_i32m1((const int32_t *)&contrib[r - 1][c + 1], vl);
            vint32m1_t s10 = __riscv_vle32_v_i32m1((const int32_t *)&contrib[r][c - 1], vl);
            vint32m1_t s11 = __riscv_vle32_v_i32m1((const int32_t *)&contrib[r][c], vl);
            vint32m1_t s12 = __riscv_vle32_v_i32m1((const int32_t *)&contrib[r][c + 1], vl);
            vint32m1_t s20 = __riscv_vle32_v_i32m1((const int32_t *)&contrib[r + 1][c - 1], vl);
            vint32m1_t s21 = __riscv_vle32_v_i32m1((const int32_t *)&contrib[r + 1][c], vl);
            vint32m1_t s22 = __riscv_vle32_v_i32m1((const int32_t *)&contrib[r + 1][c + 1], vl);

            vint32m1_t p00 = __riscv_vle32_v_i32m1((const int32_t *)&prime_mask[r - 1][c - 1], vl);
            vint32m1_t p01 = __riscv_vle32_v_i32m1((const int32_t *)&prime_mask[r - 1][c], vl);
            vint32m1_t p02 = __riscv_vle32_v_i32m1((const int32_t *)&prime_mask[r - 1][c + 1], vl);
            vint32m1_t p10 = __riscv_vle32_v_i32m1((const int32_t *)&prime_mask[r][c - 1], vl);
            vint32m1_t p11 = __riscv_vle32_v_i32m1((const int32_t *)&prime_mask[r][c], vl);
            vint32m1_t p12 = __riscv_vle32_v_i32m1((const int32_t *)&prime_mask[r][c + 1], vl);
            vint32m1_t p20 = __riscv_vle32_v_i32m1((const int32_t *)&prime_mask[r + 1][c - 1], vl);
            vint32m1_t p21 = __riscv_vle32_v_i32m1((const int32_t *)&prime_mask[r + 1][c], vl);
            vint32m1_t p22 = __riscv_vle32_v_i32m1((const int32_t *)&prime_mask[r + 1][c + 1], vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(s00, s01, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, s02, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, s10, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, s11, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, s12, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, s20, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, s21, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, s22, vl);

            vint32m1_t cntv = __riscv_vadd_vv_i32m1(p00, p01, vl);
            cntv = __riscv_vadd_vv_i32m1(cntv, p02, vl);
            cntv = __riscv_vadd_vv_i32m1(cntv, p10, vl);
            cntv = __riscv_vadd_vv_i32m1(cntv, p11, vl);
            cntv = __riscv_vadd_vv_i32m1(cntv, p12, vl);
            cntv = __riscv_vadd_vv_i32m1(cntv, p20, vl);
            cntv = __riscv_vadd_vv_i32m1(cntv, p21, vl);
            cntv = __riscv_vadd_vv_i32m1(cntv, p22, vl);

            vbool32_t mcnt = __riscv_vmsgt_vx_i32m1_b32(cntv, 0, vl);
            vint32m1_t out0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&output[r][c], out0, vl);
            vint32m1_t outv = __riscv_vdiv_vv_i32m1(sumv, cntv, vl);
            __riscv_vse32_v_i32m1_m(mcnt, (int32_t *)&output[r][c], outv, vl);

            c += (int)vl;
        }
    }
}
