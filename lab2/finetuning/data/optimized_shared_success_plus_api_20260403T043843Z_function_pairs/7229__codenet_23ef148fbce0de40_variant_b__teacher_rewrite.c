/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7229
 * Dataset record id: teacher::codenet_23ef148fbce0de40_variant_b::minimal_main_loop_v1
 * sample_id: codenet_23ef148fbce0de40_variant_b
 * split: test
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
void prime_weighted_neighbor_sum(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int limit = rows * cols + 1;
    unsigned char is_prime[limit + 1];

    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; i * i <= limit; ++i) {
        if (!is_prime[i]) {
            continue;
        }
        for (int j = i * i; j <= limit; j += i) {
            is_prime[j] = 0;
        }
    }

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            int r_end = br + 2;
            int c_end = bc + 2;
            if (r_end > rows) {
                r_end = rows;
            }
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int acc = 0;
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
                            int idx = rr * cols + cc + 2;
                            int weight = is_prime[idx] ? 2 : 1;
                            acc += src[rr][cc] * weight;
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
void prime_weighted_neighbor_sum(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int limit = rows * cols + 1;
    unsigned char is_prime[limit + 1];
    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;
    for (int i = 2; i * i <= limit; ++i) {
        if (!is_prime[i]) {
            continue;
        }
        for (int j = i * i; j <= limit; j += i) {
            is_prime[j] = 0;
        }
    }

    int weighted[rows][cols];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c + 2;
            int weight = is_prime[idx] ? 2 : 1;
            weighted[r][c] = src[r][c] * weight;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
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
                        acc += weighted[rr][cc];
                    }
                }
                dst[r][c] = acc;
            }
        }
        return;
    }

    {
        int r = 0;
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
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
                    acc += weighted[rr][cc];
                }
            }
            dst[r][c] = acc;
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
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
                    acc += weighted[rr][cc];
                }
            }
            dst[r][c] = acc;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int acc = 0;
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
                    acc += weighted[rr][cc];
                }
            }
            dst[r][c] = acc;
        }

        const int *row_m1 = weighted[r - 1];
        const int *row_0 = weighted[r];
        const int *row_p1 = weighted[r + 1];
        int *out = dst[r];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

            {
                vint32m1_t vc = __riscv_vle32_v_i32m1(&row_m1[c], vl);
                vint32m1_t vlft = __riscv_vslide1up_vx_i32m1(vc, row_m1[c - 1], vl);
                vint32m1_t vrgt = __riscv_vslide1down_vx_i32m1(vc, row_m1[c + (int)vl], vl);
                sum = __riscv_vadd_vv_i32m1(sum, vc, vl);
                sum = __riscv_vadd_vv_i32m1(sum, vlft, vl);
                sum = __riscv_vadd_vv_i32m1(sum, vrgt, vl);
            }
            {
                vint32m1_t vc = __riscv_vle32_v_i32m1(&row_0[c], vl);
                vint32m1_t vlft = __riscv_vslide1up_vx_i32m1(vc, row_0[c - 1], vl);
                vint32m1_t vrgt = __riscv_vslide1down_vx_i32m1(vc, row_0[c + (int)vl], vl);
                sum = __riscv_vadd_vv_i32m1(sum, vc, vl);
                sum = __riscv_vadd_vv_i32m1(sum, vlft, vl);
                sum = __riscv_vadd_vv_i32m1(sum, vrgt, vl);
            }
            {
                vint32m1_t vc = __riscv_vle32_v_i32m1(&row_p1[c], vl);
                vint32m1_t vlft = __riscv_vslide1up_vx_i32m1(vc, row_p1[c - 1], vl);
                vint32m1_t vrgt = __riscv_vslide1down_vx_i32m1(vc, row_p1[c + (int)vl], vl);
                sum = __riscv_vadd_vv_i32m1(sum, vc, vl);
                sum = __riscv_vadd_vv_i32m1(sum, vlft, vl);
                sum = __riscv_vadd_vv_i32m1(sum, vrgt, vl);
            }

            __riscv_vse32_v_i32m1(&out[c], sum, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_last + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    acc += weighted[rr][cc];
                }
            }
            dst[r][c_last] = acc;
        }
    }
}
