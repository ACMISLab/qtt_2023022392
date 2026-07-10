/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2941
 * Dataset record id: teacher::codenet_6cabe9ff42de638d_variant_b::grounded_direct_v1
 * sample_id: codenet_6cabe9ff42de638d_variant_b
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
long long periodic_block_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int n, int m)
{
    if (rows <= 0 || cols <= 0 || src == 0 || dst == 0) {
        return 0;
    }

    if (n <= 0) {
        n = 1;
    }
    if (m <= 0) {
        m = 1;
    }

    long long a = n;
    long long b = m;
    while (a != b) {
        while (a < b) {
            a += n;
        }
        while (b < a) {
            b += m;
        }
    }

    int row_radius = (int)(a % 3) + 1;
    int col_radius = (int)(a % 4) + 1;
    int block_h = n + (int)(a % 2);
    int block_w = m + (int)(a % 2);

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    long long sum = 0;
                    int count = 0;

                    int rr = r - row_radius;
                    while (rr <= r + row_radius) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - col_radius;
                            while (cc <= c + col_radius) {
                                if (cc >= 0 && cc < cols) {
                                    sum += src[rr][cc];
                                    count += 1;
                                }
                                cc += m;
                            }
                        }
                        rr += n;
                    }

                    if (count == 0) {
                        dst[r][c] = src[r][c];
                    } else {
                        dst[r][c] = (int)(sum / count);
                    }
                    c += 1;
                }
                r += 1;
            }
            bc += block_w;
        }
        br += block_h;
    }

    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long periodic_block_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int n, int m)
{
    if (rows <= 0 || cols <= 0 || src == 0 || dst == 0) {
        return 0;
    }

    if (n <= 0) {
        n = 1;
    }
    if (m <= 0) {
        m = 1;
    }

    long long a = n;
    long long b = m;
    while (a != b) {
        while (a < b) {
            a += n;
        }
        while (b < a) {
            b += m;
        }
    }

    int row_radius = (int)(a % 3) + 1;
    int col_radius = (int)(a % 4) + 1;
    int block_h = n + (int)(a % 2);
    int block_w = m + (int)(a % 2);

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;

                if (m == 1) {
                    while (c < c_end && c < col_radius) {
                        long long sum = 0;
                        int count = 0;
                        int rr = r - row_radius;
                        while (rr <= r + row_radius) {
                            if (rr >= 0 && rr < rows) {
                                int cc = c - col_radius;
                                while (cc <= c + col_radius) {
                                    if (cc >= 0 && cc < cols) {
                                        sum += src[rr][cc];
                                        count += 1;
                                    }
                                    cc += m;
                                }
                            }
                            rr += n;
                        }
                        if (count == 0) {
                            dst[r][c] = src[r][c];
                        } else {
                            dst[r][c] = (int)(sum / count);
                        }
                        c += 1;
                    }

                    int vec_limit = c_end;
                    int col_hi = cols - col_radius;
                    if (vec_limit > col_hi) {
                        vec_limit = col_hi;
                    }

                    while (c < vec_limit) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_limit - c));
                        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
                        int count = 0;

                        int rr = r - row_radius;
                        while (rr <= r + row_radius) {
                            if (rr >= 0 && rr < rows) {
                                for (int dc = -col_radius; dc <= col_radius; ++dc) {
                                    vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)&src[rr][c + dc], vl);
                                    vsum = __riscv_vwadd_wv_i64m2(vsum, vx, vl);
                                }
                                count += (2 * col_radius + 1);
                            }
                            rr += n;
                        }

                        if (count == 0) {
                            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c], vl);
                            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], vsrc, vl);
                        } else {
                            vint64m2_t vq = __riscv_vdiv_vx_i64m2(vsum, (int64_t)count, vl);
                            vint32m1_t vout = __riscv_vnsra_wx_i32m1(vq, 0, vl);
                            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], vout, vl);
                        }

                        c += (int)vl;
                    }
                }

                while (c < c_end) {
                    long long sum = 0;
                    int count = 0;

                    int rr = r - row_radius;
                    while (rr <= r + row_radius) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - col_radius;
                            while (cc <= c + col_radius) {
                                if (cc >= 0 && cc < cols) {
                                    sum += src[rr][cc];
                                    count += 1;
                                }
                                cc += m;
                            }
                        }
                        rr += n;
                    }

                    if (count == 0) {
                        dst[r][c] = src[r][c];
                    } else {
                        dst[r][c] = (int)(sum / count);
                    }
                    c += 1;
                }

                r += 1;
            }

            bc += block_w;
        }

        br += block_h;
    }

    return a;
}
