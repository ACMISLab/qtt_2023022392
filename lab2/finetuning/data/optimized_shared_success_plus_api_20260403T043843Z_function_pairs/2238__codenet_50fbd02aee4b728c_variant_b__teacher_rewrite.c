/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2238
 * Dataset record id: teacher::codenet_50fbd02aee4b728c_variant_b::grounded_direct_v1
 * sample_id: codenet_50fbd02aee4b728c_variant_b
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
void neighborhood_prime_pressure(const int *grid, int rows, int cols, int max_value, unsigned char *is_prime, int *pressure) {
    if (!grid || !is_prime || !pressure || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    if (max_value >= 0) is_prime[0] = 0;
    if (max_value >= 1) is_prime[1] = 0;

    for (int i = 2; (long long)i * i <= max_value; ++i) {
        if (!is_prime[i]) continue;
        for (int j = i * i; j <= max_value; j += i) {
            is_prime[j] = 0;
        }
    }

    int mod_base = max_value + 1;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int score = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;
                int row_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) continue;

                    int v = grid[row_base + cc];
                    if (v < 0) v = -v;
                    if (v > max_value) {
                        v = (max_value > 0) ? (v % mod_base) : 0;
                    }

                    if (is_prime[v]) {
                        score += v + 1;
                    } else {
                        score -= (v & 1) ? 1 : 2;
                    }
                }
            }
            pressure[r * cols + c] = score;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_prime_pressure(const int *grid,
                                 int rows,
                                 int cols,
                                 int max_value,
                                 unsigned char *is_prime,
                                 int *pressure)
{
    if (!grid || !is_prime || !pressure || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    if (max_value >= 0) is_prime[0] = 0;
    if (max_value >= 1) is_prime[1] = 0;

    for (int i = 2; (long long)i * (long long)i <= max_value; ++i) {
        if (!is_prime[i]) continue;
        for (int j = i * i; j <= max_value; j += i) {
            is_prime[j] = 0;
        }
    }

    int contrib[max_value + 1];
    for (int i = 0; i <= max_value; ++i) {
        if (is_prime[i]) {
            contrib[i] = i + 1;
        } else {
            contrib[i] = (i & 1) ? -1 : -2;
        }
    }

    const int mod_base = max_value + 1;

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int score = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) continue;
                    int row_base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) continue;

                        int v = grid[row_base + cc];
                        if (v < 0) v = -v;
                        if (v > max_value) {
                            v = (max_value > 0) ? (v % mod_base) : 0;
                        }
                        score += contrib[v];
                    }
                }
                pressure[r * cols + c] = score;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int r = 0;
        int score = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) continue;
            int row_base = rr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) continue;

                int v = grid[row_base + cc];
                if (v < 0) v = -v;
                if (v > max_value) {
                    v = (max_value > 0) ? (v % mod_base) : 0;
                }
                score += contrib[v];
            }
        }
        pressure[r * cols + c] = score;
    }

    for (int c = 0; c < cols; ++c) {
        int r = rows - 1;
        int score = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) continue;
            int row_base = rr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) continue;

                int v = grid[row_base + cc];
                if (v < 0) v = -v;
                if (v > max_value) {
                    v = (max_value > 0) ? (v % mod_base) : 0;
                }
                score += contrib[v];
            }
        }
        pressure[r * cols + c] = score;
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int score = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;
                int row_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) continue;

                    int v = grid[row_base + cc];
                    if (v < 0) v = -v;
                    if (v > max_value) {
                        v = (max_value > 0) ? (v % mod_base) : 0;
                    }
                    score += contrib[v];
                }
            }
            pressure[r * cols + c] = score;
        }

        {
            int c = cols - 1;
            int score = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;
                int row_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) continue;

                    int v = grid[row_base + cc];
                    if (v < 0) v = -v;
                    if (v > max_value) {
                        v = (max_value > 0) ? (v % mod_base) : 0;
                    }
                    score += contrib[v];
                }
            }
            pressure[r * cols + c] = score;
        }

        const int *row_m1 = grid + (r - 1) * cols;
        const int *row_0 = grid + r * cols;
        const int *row_p1 = grid + (r + 1) * cols;

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            const int *rowsrcs[3] = { row_m1, row_0, row_p1 };
            for (int dr = 0; dr < 3; ++dr) {
                const int *rp = rowsrcs[dr];
                for (int dc = -1; dc <= 1; ++dc) {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(rp + c + dc), vl);

                    vint32m1_t sgn = __riscv_vsra_vx_i32m1(v, 31, vl);
                    v = __riscv_vxor_vv_i32m1(v, sgn, vl);
                    v = __riscv_vsub_vv_i32m1(v, sgn, vl);

                    if (max_value == 0) {
                        v = __riscv_vmv_v_x_i32m1(0, vl);
                    } else {
                        vbool32_t m_over = __riscv_vmsgt_vx_i32m1_b32(v, max_value, vl);
                        vint32m1_t vmod = __riscv_vrem_vx_i32m1(v, mod_base, vl);
                        v = __riscv_vmerge_vvm_i32m1(v, vmod, m_over, vl);
                    }

                    vuint32m1_t idx_u = __riscv_vreinterpret_v_i32m1_u32m1(v);
                    vuint32m1_t off = __riscv_vsll_vx_u32m1(idx_u, 2, vl);
                    vint32m1_t vcont = __riscv_vluxei32_v_i32m1((const int32_t *)contrib, off, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vcont, vl);
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(pressure + r * cols + c), vsum, vl);
            c += (int)vl;
        }
    }
}
