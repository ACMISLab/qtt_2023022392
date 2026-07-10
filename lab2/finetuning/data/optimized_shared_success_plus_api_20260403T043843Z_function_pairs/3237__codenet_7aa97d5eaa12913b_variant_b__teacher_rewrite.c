/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3237
 * Dataset record id: teacher::codenet_7aa97d5eaa12913b_variant_b::grounded_direct_v1
 * sample_id: codenet_7aa97d5eaa12913b_variant_b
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
void prime_gated_block_stencil(int rows, int cols, const int input[rows][cols], int limit, int output[rows][cols])
{
    if (rows <= 0 || cols <= 0 || input == 0 || output == 0) {
        return;
    }

    int safe_limit = limit;
    if (safe_limit < 2) {
        safe_limit = 2;
    }

    unsigned char isp[safe_limit + 1];
    int primes[safe_limit + 1];
    for (int i = 0; i <= safe_limit; ++i) {
        isp[i] = 1;
    }
    isp[0] = 0;
    isp[1] = 0;

    int prime_count = 0;
    for (int i = 2; i <= safe_limit; ++i) {
        if (isp[i]) {
            primes[prime_count++] = i;
            for (int j = 2; j <= safe_limit / i; ++j) {
                isp[i * j] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    long long v = input[r][c];
                    if (v < 0) {
                        v = -v;
                    }

                    if (v > safe_limit || !isp[(int)v]) {
                        output[r][c] = 0;
                        continue;
                    }

                    int sum = 0;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += input[rr][cc];
                        }
                    }

                    output[r][c] = sum + primes[(r + c) % prime_count];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_gated_block_stencil(int rows, int cols, const int input[rows][cols], int limit,
                               int output[rows][cols])
{
    if (rows <= 0 || cols <= 0 || input == 0 || output == 0) {
        return;
    }

    int safe_limit = limit;
    if (safe_limit < 2) {
        safe_limit = 2;
    }

    unsigned char isp[safe_limit + 1];
    int primes[safe_limit + 1];
    for (int i = 0; i <= safe_limit; ++i) {
        isp[i] = 1;
    }
    isp[0] = 0;
    isp[1] = 0;

    int prime_count = 0;
    for (int i = 2; i <= safe_limit; ++i) {
        if (isp[i]) {
            primes[prime_count++] = i;
            for (int j = 2; j <= safe_limit / i; ++j) {
                isp[i * j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (r > 0 && r + 1 < rows && cols > 2) {
            uint8_t gate_row[cols];
            int prime_row[cols];

            int pidx = r % prime_count;
            for (int c = 0; c < cols; ++c) {
                long long v = input[r][c];
                if (v < 0) {
                    v = -v;
                }
                gate_row[c] = (uint8_t)((v <= safe_limit && isp[(int)v]) ? 1 : 0);

                prime_row[c] = primes[pidx];
                pidx++;
                if (pidx == prime_count) {
                    pidx = 0;
                }
            }

            {
                int c = 0;
                if (!gate_row[c]) {
                    output[r][c] = 0;
                } else {
                    int sum = 0;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += input[rr][cc];
                        }
                    }
                    output[r][c] = sum + prime_row[c];
                }
            }

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t v00 = __riscv_vle32_v_i32m1(&input[r - 1][c - 1], vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1(&input[r - 1][c], vl);
                vint32m1_t v02 = __riscv_vle32_v_i32m1(&input[r - 1][c + 1], vl);
                vint32m1_t v10 = __riscv_vle32_v_i32m1(&input[r][c - 1], vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1(&input[r][c], vl);
                vint32m1_t v12 = __riscv_vle32_v_i32m1(&input[r][c + 1], vl);
                vint32m1_t v20 = __riscv_vle32_v_i32m1(&input[r + 1][c - 1], vl);
                vint32m1_t v21 = __riscv_vle32_v_i32m1(&input[r + 1][c], vl);
                vint32m1_t v22 = __riscv_vle32_v_i32m1(&input[r + 1][c + 1], vl);

                sumv = __riscv_vadd_vv_i32m1(sumv, v00, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v01, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v02, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v10, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v11, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v12, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v20, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v21, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, v22, vl);

                vint32m1_t primev = __riscv_vle32_v_i32m1(&prime_row[c], vl);
                vint32m1_t outv = __riscv_vadd_vv_i32m1(sumv, primev, vl);

                vuint8mf4_t gv = __riscv_vle8_v_u8mf4(&gate_row[c], vl);
                vbool32_t gmask = __riscv_vmsne_vx_u8mf4_b32(gv, 0, vl);

                vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t out = __riscv_vmerge_vvm_i32m1(zero, outv, gmask, vl);
                __riscv_vse32_v_i32m1(&output[r][c], out, vl);

                c += (int)vl;
            }

            {
                int c2 = cols - 1;
                if (!gate_row[c2]) {
                    output[r][c2] = 0;
                } else {
                    int sum = 0;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        for (int cc = c2 - 1; cc <= c2 + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += input[rr][cc];
                        }
                    }
                    output[r][c2] = sum + prime_row[c2];
                }
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                long long v = input[r][c];
                if (v < 0) {
                    v = -v;
                }

                if (v > safe_limit || !isp[(int)v]) {
                    output[r][c] = 0;
                    continue;
                }

                int sum = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += input[rr][cc];
                    }
                }

                output[r][c] = sum + primes[(r + c) % prime_count];
            }
        }
    }
}
