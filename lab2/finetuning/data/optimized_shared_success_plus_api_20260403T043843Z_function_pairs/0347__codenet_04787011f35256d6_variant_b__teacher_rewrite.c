/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0347
 * Dataset record id: teacher::codenet_04787011f35256d6_variant_b::grounded_direct_v1
 * sample_id: codenet_04787011f35256d6_variant_b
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
int accumulate_prime_neighbors_blocked(const int *grid, int rows, int cols, int max_value,
                                       unsigned char *vis, int *prime_list, int *out) {
    if (!grid || !vis || !prime_list || !out || rows <= 0 || cols <= 0 || max_value < 2) {
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        vis[i] = 0;
    }
    vis[0] = 1;
    vis[1] = 1;

    int prime_count = 0;
    for (int i = 2; i <= max_value; ++i) {
        if (!vis[i]) {
            prime_list[prime_count++] = i;
            if ((long long)i * (long long)i <= (long long)max_value) {
                for (int j = i * i; j <= max_value; j += i) {
                    vis[j] = 1;
                }
            }
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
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
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const int *row_ptr = grid + rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            int v = row_ptr[cc];
                            if (v >= 2 && v <= max_value && !vis[v]) {
                                sum += v;
                            }
                        }
                    }
                    out[r * cols + c] = sum;
                }
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_prime_neighbors_blocked(const int *grid, int rows, int cols, int max_value, unsigned char *vis, int *prime_list, int *out)
{
    if (!grid || !vis || !prime_list || !out || rows <= 0 || cols <= 0 || max_value < 2) {
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        vis[i] = 0;
    }
    vis[0] = 1;
    vis[1] = 1;

    int prime_count = 0;
    for (int i = 2; i <= max_value; ++i) {
        if (!vis[i]) {
            prime_list[prime_count++] = i;
            if ((long long)i * (long long)i <= (long long)max_value) {
                for (int j = i * i; j <= max_value; j += i) {
                    vis[j] = 1;
                }
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const int *row_ptr = grid + rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int v = row_ptr[cc];
                        if (v >= 2 && v <= max_value && !vis[v]) {
                            sum += v;
                        }
                    }
                }
                out[r * cols + c] = sum;
            }
        }
        return prime_count;
    }

    {
        for (int c = 0; c < cols; ++c) {
            int sum0 = 0;
            int sum1 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr0 = 0 + dr;
                int rr1 = (rows - 1) + dr;
                if (0 <= rr0 && rr0 < rows) {
                    const int *row_ptr = grid + rr0 * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (0 <= cc && cc < cols) {
                            int v = row_ptr[cc];
                            if (v >= 2 && v <= max_value && !vis[v]) {
                                sum0 += v;
                            }
                        }
                    }
                }
                if (0 <= rr1 && rr1 < rows) {
                    const int *row_ptr = grid + rr1 * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (0 <= cc && cc < cols) {
                            int v = row_ptr[cc];
                            if (v >= 2 && v <= max_value && !vis[v]) {
                                sum1 += v;
                            }
                        }
                    }
                }
            }
            out[c] = sum0;
            out[(rows - 1) * cols + c] = sum1;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = grid + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = 0 + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = row_ptr[cc];
                    if (v >= 2 && v <= max_value && !vis[v]) {
                        sum += v;
                    }
                }
            }
            out[r * cols + 0] = sum;
        }

        {
            int sum = 0;
            int c = cols - 1;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = grid + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = row_ptr[cc];
                    if (v >= 2 && v <= max_value && !vis[v]) {
                        sum += v;
                    }
                }
            }
            out[r * cols + c] = sum;
        }

        int c = 1;
        int end = cols - 1;
        while (c < end) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(end - c));
            vint32m4_t sum_vec = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);

#define ADD_PRIME_I32M4(v_)                                                   \
    do {                                                                      \
        vint32m4_t _v = (v_);                                                 \
        vbool8_t _mge2 = __riscv_vmsge_vx_i32m4_b8(_v, 2, vl);                \
        vbool8_t _mle = __riscv_vmsle_vx_i32m4_b8(_v, max_value, vl);         \
        vbool8_t _minr = __riscv_vmand_mm_b8(_mge2, _mle, vl);                \
        vint32m4_t _clamp = __riscv_vmax_vx_i32m4(_v, 0, vl);                 \
        _clamp = __riscv_vmin_vx_i32m4(_clamp, max_value, vl);               \
        vuint32m4_t _idx = __riscv_vreinterpret_v_i32m4_u32m4(_clamp);        \
        vuint8m1_t _visv = __riscv_vluxei32_v_u8m1(vis, _idx, vl);            \
        vbool8_t _mprime = __riscv_vmseq_vx_u8m1_b8(_visv, 0, vl);            \
        vbool8_t _m = __riscv_vmand_mm_b8(_minr, _mprime, vl);                \
        vint32m4_t _contrib = __riscv_vmerge_vvm_i32m4(vzero, _v, _m, vl);    \
        sum_vec = __riscv_vadd_vv_i32m4(sum_vec, _contrib, vl);               \
    } while (0)

            const int *rowm1 = grid + (r - 1) * cols + c;
            const int *row0 = grid + r * cols + c;
            const int *rowp1 = grid + (r + 1) * cols + c;

            vint32m4_t v;
            v = __riscv_vle32_v_i32m4(rowm1 - 1, vl);
            ADD_PRIME_I32M4(v);
            v = __riscv_vle32_v_i32m4(rowm1, vl);
            ADD_PRIME_I32M4(v);
            v = __riscv_vle32_v_i32m4(rowm1 + 1, vl);
            ADD_PRIME_I32M4(v);

            v = __riscv_vle32_v_i32m4(row0 - 1, vl);
            ADD_PRIME_I32M4(v);
            v = __riscv_vle32_v_i32m4(row0, vl);
            ADD_PRIME_I32M4(v);
            v = __riscv_vle32_v_i32m4(row0 + 1, vl);
            ADD_PRIME_I32M4(v);

            v = __riscv_vle32_v_i32m4(rowp1 - 1, vl);
            ADD_PRIME_I32M4(v);
            v = __riscv_vle32_v_i32m4(rowp1, vl);
            ADD_PRIME_I32M4(v);
            v = __riscv_vle32_v_i32m4(rowp1 + 1, vl);
            ADD_PRIME_I32M4(v);

            __riscv_vse32_v_i32m4(out + r * cols + c, sum_vec, vl);
            c += (int)vl;
        }
    }

    return prime_count;
}
