/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0546
 * Dataset record id: teacher::codenet_123c0b4452791564_variant_b::grounded_direct_v1
 * sample_id: codenet_123c0b4452791564_variant_b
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
void compute_tiled_factorial_stencil(int rows, int cols, const int src[rows][cols], long long dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    long long fact[21];
    fact[0] = 1;
    for (int i = 1; i <= 20; ++i) {
        fact[i] = fact[i - 1] * i;
    }

    for (int rb = 0; rb < rows; rb += 4) {
        int r_end = rb + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += 4) {
            int c_end = cb + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                for (int c = cb; c < c_end; ++c) {
                    long long acc = 0;
                    int w = 1;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                acc += (long long)src[rr][cc] * fact[w];
                            }
                            ++w;
                        }
                    }

                    dst[r][c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_tiled_factorial_stencil(int rows, int cols, const int src[rows][cols], long long dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    static const long long fact[10] = {0, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880};
    const int64_t k1 = (int64_t)fact[1];
    const int64_t k2 = (int64_t)fact[2];
    const int64_t k3 = (int64_t)fact[3];
    const int64_t k4 = (int64_t)fact[4];
    const int64_t k5 = (int64_t)fact[5];
    const int64_t k6 = (int64_t)fact[6];
    const int64_t k7 = (int64_t)fact[7];
    const int64_t k8 = (int64_t)fact[8];
    const int64_t k9 = (int64_t)fact[9];

    const size_t stride = (size_t)cols;
    const size_t count = (size_t)rows * stride;
    int64_t *src64 = (int64_t *)malloc(count * sizeof(int64_t));
    if (!src64) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                long long acc = 0;
                int w = 1;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            acc += (long long)src[rr][cc] * fact[w];
                        }
                        ++w;
                    }
                }
                dst[r][c] = acc;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = src[r];
        int64_t *dst_row = src64 + (size_t)r * stride;
        for (int c = 0; c < cols; ++c) {
            dst_row[c] = (int64_t)src_row[c];
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                long long acc = 0;
                int w = 1;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            acc += (long long)src[rr][cc] * fact[w];
                        }
                        ++w;
                    }
                }
                dst[r][c] = acc;
            }
            continue;
        }

        {
            long long acc = 0;
            int w = 1;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = -1; cc <= 1; ++cc) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        acc += (long long)src[rr][cc] * fact[w];
                    }
                    ++w;
                }
            }
            dst[r][0] = acc;
        }

        int c = 1;
        const int vec_end = cols - 1;
        while (c < vec_end) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(vec_end - c));

            const int64_t *row_m1 = src64 + (size_t)(r - 1) * stride;
            const int64_t *row_0 = src64 + (size_t)r * stride;
            const int64_t *row_p1 = src64 + (size_t)(r + 1) * stride;

            vint64m1_t v1 = __riscv_vle64_v_i64m1(row_m1 + (size_t)(c - 1), vl);
            vint64m1_t v2 = __riscv_vle64_v_i64m1(row_m1 + (size_t)c, vl);
            vint64m1_t v3 = __riscv_vle64_v_i64m1(row_m1 + (size_t)(c + 1), vl);
            vint64m1_t v4 = __riscv_vle64_v_i64m1(row_0 + (size_t)(c - 1), vl);
            vint64m1_t v5 = __riscv_vle64_v_i64m1(row_0 + (size_t)c, vl);
            vint64m1_t v6 = __riscv_vle64_v_i64m1(row_0 + (size_t)(c + 1), vl);
            vint64m1_t v7 = __riscv_vle64_v_i64m1(row_p1 + (size_t)(c - 1), vl);
            vint64m1_t v8 = __riscv_vle64_v_i64m1(row_p1 + (size_t)c, vl);
            vint64m1_t v9 = __riscv_vle64_v_i64m1(row_p1 + (size_t)(c + 1), vl);

            vint64m1_t accv = __riscv_vmul_vx_i64m1(v1, k1, vl);
            accv = __riscv_vadd_vv_i64m1(accv, __riscv_vmul_vx_i64m1(v2, k2, vl), vl);
            accv = __riscv_vadd_vv_i64m1(accv, __riscv_vmul_vx_i64m1(v3, k3, vl), vl);
            accv = __riscv_vadd_vv_i64m1(accv, __riscv_vmul_vx_i64m1(v4, k4, vl), vl);
            accv = __riscv_vadd_vv_i64m1(accv, __riscv_vmul_vx_i64m1(v5, k5, vl), vl);
            accv = __riscv_vadd_vv_i64m1(accv, __riscv_vmul_vx_i64m1(v6, k6, vl), vl);
            accv = __riscv_vadd_vv_i64m1(accv, __riscv_vmul_vx_i64m1(v7, k7, vl), vl);
            accv = __riscv_vadd_vv_i64m1(accv, __riscv_vmul_vx_i64m1(v8, k8, vl), vl);
            accv = __riscv_vadd_vv_i64m1(accv, __riscv_vmul_vx_i64m1(v9, k9, vl), vl);

            __riscv_vse64_v_i64m1((int64_t *)&dst[r][c], accv, vl);
            c += (int)vl;
        }

        {
            const int c_last = cols - 1;
            long long acc = 0;
            int w = 1;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c_last - 1; cc <= c_last + 1; ++cc) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        acc += (long long)src[rr][cc] * fact[w];
                    }
                    ++w;
                }
            }
            dst[r][c_last] = acc;
        }
    }

    free(src64);
}
