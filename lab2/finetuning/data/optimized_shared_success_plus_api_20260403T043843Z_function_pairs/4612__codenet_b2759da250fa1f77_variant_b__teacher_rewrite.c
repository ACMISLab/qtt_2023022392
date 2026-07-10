/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4612
 * Dataset record id: teacher::codenet_b2759da250fa1f77_variant_b::grounded_direct_v1
 * sample_id: codenet_b2759da250fa1f77_variant_b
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
int sieve_blocked_neighborhood_sum(const int *matrix, int rows, int cols, int limit, unsigned char *is_prime, int *out) {
    if (!matrix || !is_prime || !out || rows <= 0 || cols <= 0 || limit < 2) {
        return -1;
    }

    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int p = 2; (long long)p * (long long)p <= limit; ++p) {
        if (!is_prime[p]) {
            continue;
        }
        for (int k = p * p; k <= limit; k += p) {
            is_prime[k] = 0;
        }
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
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        int row_base = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            int v = matrix[row_base + nc];
                            if (v >= 0 && v <= limit && is_prime[v]) {
                                sum += v;
                            }
                        }
                    }
                    out[r * cols + c] = sum;
                }
            }
        }
    }

    return rows * cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_blocked_neighborhood_sum(const int *matrix, int rows, int cols, int limit, unsigned char *is_prime, int *out) {
    if (!matrix || !is_prime || !out || rows <= 0 || cols <= 0 || limit < 2) {
        return -1;
    }

    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int p = 2; (long long)p * (long long)p <= limit; ++p) {
        if (!is_prime[p]) {
            continue;
        }
        for (int k = p * p; k <= limit; k += p) {
            is_prime[k] = 0;
        }
    }

    const int last_r = rows - 1;
    const int last_c = cols - 1;
    const uint8_t *prime = (const uint8_t *)is_prime;

    for (int c = 0; c < cols; ++c) {
        int sum = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = dr;
            if (nr < 0 || nr >= rows) {
                continue;
            }
            int row_base = nr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                int v = matrix[row_base + nc];
                if (v > 1 && v <= limit && is_prime[v]) {
                    sum += v;
                }
            }
        }
        out[c] = sum;
    }

    if (rows > 1) {
        int r = last_r;
        int out_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int row_base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = matrix[row_base + nc];
                    if (v > 1 && v <= limit && is_prime[v]) {
                        sum += v;
                    }
                }
            }
            out[out_base + c] = sum;
        }
    }

    for (int r = 1; r < last_r; ++r) {
        int out_base = r * cols;

        {
            int c = 0;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                int row_base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = matrix[row_base + nc];
                    if (v > 1 && v <= limit && is_prime[v]) {
                        sum += v;
                    }
                }
            }
            out[out_base] = sum;
        }

        if (cols > 1) {
            int c = last_c;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                int row_base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = matrix[row_base + nc];
                    if (v > 1 && v <= limit && is_prime[v]) {
                        sum += v;
                    }
                }
            }
            out[out_base + c] = sum;
        }
    }

    if (rows > 2 && cols > 2) {
        for (int r = 1; r < last_r; ++r) {
            const int *up_ptr = matrix + (r - 1) * cols;
            const int *md_ptr = matrix + r * cols;
            const int *dn_ptr = matrix + (r + 1) * cols;
            int *out_row = out + r * cols;

            int c = 1;
            while (c < last_c) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(last_c - c));

                const int *up = up_ptr + (c - 1);
                const int *md = md_ptr + (c - 1);
                const int *dn = dn_ptr + (c - 1);

                vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

                {
                    vint32m1_t v = __riscv_vle32_v_i32m1(up + 0, vl);
                    vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                    vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                    vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, prime, idx, vl);
                    vbool32_t m_prime =
                        __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
                }
                {
                    vint32m1_t v = __riscv_vle32_v_i32m1(up + 1, vl);
                    vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                    vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                    vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, prime, idx, vl);
                    vbool32_t m_prime =
                        __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
                }
                {
                    vint32m1_t v = __riscv_vle32_v_i32m1(up + 2, vl);
                    vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                    vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                    vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, prime, idx, vl);
                    vbool32_t m_prime =
                        __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
                }
                {
                    vint32m1_t v = __riscv_vle32_v_i32m1(md + 0, vl);
                    vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                    vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                    vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, prime, idx, vl);
                    vbool32_t m_prime =
                        __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
                }
                {
                    vint32m1_t v = __riscv_vle32_v_i32m1(md + 1, vl);
                    vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                    vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                    vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, prime, idx, vl);
                    vbool32_t m_prime =
                        __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
                }
                {
                    vint32m1_t v = __riscv_vle32_v_i32m1(md + 2, vl);
                    vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                    vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                    vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, prime, idx, vl);
                    vbool32_t m_prime =
                        __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
                }
                {
                    vint32m1_t v = __riscv_vle32_v_i32m1(dn + 0, vl);
                    vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                    vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                    vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, prime, idx, vl);
                    vbool32_t m_prime =
                        __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
                }
                {
                    vint32m1_t v = __riscv_vle32_v_i32m1(dn + 1, vl);
                    vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                    vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                    vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, prime, idx, vl);
                    vbool32_t m_prime =
                        __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
                }
                {
                    vint32m1_t v = __riscv_vle32_v_i32m1(dn + 2, vl);
                    vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                    vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                    vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, prime, idx, vl);
                    vbool32_t m_prime =
                        __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
                }

                __riscv_vse32_v_i32m1(out_row + c, v_sum, vl);
                c += (int)vl;
            }
        }
    }

    return rows * cols;
}
