/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1453
 * Dataset record id: teacher::codenet_34a1015efa9a176e_variant_b::grounded_direct_v1
 * sample_id: codenet_34a1015efa9a176e_variant_b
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
void compute_blocked_neighbor_sieve(int rows, int cols, const int src[rows][cols], int dst[rows][cols], unsigned char active[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    active[r][c] = 1;
                    dst[r][c] = 0;
                }
            }
        }
    }

    int total = rows * cols;
    for (int base = 2; base <= total; ++base) {
        int idx = base - 1;
        int r = idx / cols;
        int c = idx % cols;

        if (!active[r][c]) {
            continue;
        }

        int local_sum = 0;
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
                local_sum += src[rr][cc];
            }
        }
        dst[r][c] = local_sum;

        for (int k = base + base; k <= total; k += base) {
            int mk = k - 1;
            int mr = mk / cols;
            int mc = mk % cols;
            active[mr][mc] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_blocked_neighbor_sieve(int rows, int cols, const int src[rows][cols], int dst[rows][cols], unsigned char active[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int c8 = 0;
        unsigned char *arow = (unsigned char *)&active[r][0];
        while (c8 < cols) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - c8));
            vuint8m1_t v1 = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vse8_v_u8m1(arow + c8, v1, vl);
            c8 += (int)vl;
        }

        int c = 0;
        int32_t *drow = (int32_t *)&dst[r][0];
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(drow + c, vz, vl);
            c += (int)vl;
        }
    }

    int total = rows * cols;
    unsigned char *af = (unsigned char *)&active[0][0];

    for (int base = 2; base <= total; ++base) {
        int idx = base - 1;
        if (!af[idx]) {
            continue;
        }

        int start = base + base - 1;
        if (start >= total) {
            continue;
        }
        int count = (total - 1 - start) / base + 1;

        unsigned char *p = af + start;
        ptrdiff_t stride = (ptrdiff_t)base;
        size_t n = (size_t)count;
        while (n > 0) {
            size_t vl = __riscv_vsetvl_e8m1(n);
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vsse8_v_u8m1(p, stride, vz, vl);
            p += (ptrdiff_t)vl * stride;
            n -= vl;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int local_sum = 0;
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
                        local_sum += src[rr][cc];
                    }
                }
                dst[r][c] = local_sum;
            }
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            int local_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = 0 + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local_sum += src[rr][cc];
                }
            }
            dst[0][c] = local_sum;
        }

        for (int c = 0; c < cols; ++c) {
            int local_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = (rows - 1) + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local_sum += src[rr][cc];
                }
            }
            dst[rows - 1][c] = local_sum;
        }

        for (int r = 1; r < rows - 1; ++r) {
            {
                int local_sum = 0;
                int c = 0;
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
                        local_sum += src[rr][cc];
                    }
                }
                dst[r][0] = local_sum;
            }

            {
                int local_sum = 0;
                int c = cols - 1;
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
                        local_sum += src[rr][cc];
                    }
                }
                dst[r][cols - 1] = local_sum;
            }

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                const int32_t *s0 = (const int32_t *)&src[r - 1][c - 1];
                const int32_t *s1 = (const int32_t *)&src[r][c - 1];
                const int32_t *s2 = (const int32_t *)&src[r + 1][c - 1];

                vint32m1_t a00 = __riscv_vle32_v_i32m1(s0, vl);
                vint32m1_t a01 = __riscv_vle32_v_i32m1(s0 + 1, vl);
                vint32m1_t a02 = __riscv_vle32_v_i32m1(s0 + 2, vl);

                vint32m1_t a10 = __riscv_vle32_v_i32m1(s1, vl);
                vint32m1_t a11 = __riscv_vle32_v_i32m1(s1 + 1, vl);
                vint32m1_t a12 = __riscv_vle32_v_i32m1(s1 + 2, vl);

                vint32m1_t a20 = __riscv_vle32_v_i32m1(s2, vl);
                vint32m1_t a21 = __riscv_vle32_v_i32m1(s2 + 1, vl);
                vint32m1_t a22 = __riscv_vle32_v_i32m1(s2 + 2, vl);

                vint32m1_t sum0 = __riscv_vadd_vv_i32m1(a00, a01, vl);
                sum0 = __riscv_vadd_vv_i32m1(sum0, a02, vl);

                vint32m1_t sum1 = __riscv_vadd_vv_i32m1(a10, a11, vl);
                sum1 = __riscv_vadd_vv_i32m1(sum1, a12, vl);

                vint32m1_t sum2 = __riscv_vadd_vv_i32m1(a20, a21, vl);
                sum2 = __riscv_vadd_vv_i32m1(sum2, a22, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(sum0, sum1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, sum2, vl);

                __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], sum, vl);
                c += (int)vl;
            }
        }
    }

    int *df = (int *)&dst[0][0];
    if (total > 0) {
        df[0] = 0;
    }
    for (int i = 1; i < total; ++i) {
        if (!af[i]) {
            df[i] = 0;
        }
    }
}
