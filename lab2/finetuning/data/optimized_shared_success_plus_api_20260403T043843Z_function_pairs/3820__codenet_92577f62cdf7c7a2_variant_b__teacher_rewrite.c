/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3820
 * Dataset record id: teacher::codenet_92577f62cdf7c7a2_variant_b::grounded_direct_v1
 * sample_id: codenet_92577f62cdf7c7a2_variant_b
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
void sieve_weighted_neighbor_sum(const int *grid, int rows, int cols, int max_value, unsigned char *vis, int *out) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (max_value < 2) {
        for (int i = 0; i < rows * cols; ++i) {
            out[i] = 0;
        }
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        vis[i] = 0;
    }
    vis[0] = 1;
    vis[1] = 1;

    for (int i = 2; (long long)i * i <= max_value; ++i) {
        if (!vis[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                vis[j] = 1;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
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
                    int prime = (v >= 2 && v <= max_value && vis[v] == 0) ? 1 : 0;
                    acc += (dr == 0 && dc == 0) ? (prime * 2) : prime;
                }
            }
            out[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_weighted_neighbor_sum(const int *grid,
                                 int rows,
                                 int cols,
                                 int max_value,
                                 unsigned char *vis,
                                 int *out)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (max_value < 2) {
        const int total = rows * cols;
        for (int i = 0; i < total; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            __riscv_vse32_v_i32m1(out + i, __riscv_vmv_v_x_i32m1(0, vl), vl);
            i += (int)vl;
        }
        return;
    }

    {
        const int vis_len = max_value + 1;
        for (int i = 0; i < vis_len; ) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(vis_len - i));
            __riscv_vse8_v_u8m1((uint8_t *)(vis + i), __riscv_vmv_v_x_u8m1(0, vl), vl);
            i += (int)vl;
        }
        vis[0] = 1;
        vis[1] = 1;
    }

    for (int i = 2; (long long)i * (long long)i <= max_value; ++i) {
        if (!vis[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                vis[j] = 1;
            }
        }
    }

    const uint8_t *vis_u8 = (const uint8_t *)vis;

    for (int r = 0; r < rows; ++r) {
        if (cols <= 2 || r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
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
                        int prime = (v >= 2 && v <= max_value && vis[v] == 0) ? 1 : 0;
                        acc += (dr == 0 && dc == 0) ? (prime * 2) : prime;
                    }
                }
                out[r * cols + c] = acc;
            }
            continue;
        }

        {
            int acc0 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                const int *row_ptr = grid + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = row_ptr[cc];
                    int prime = (v >= 2 && v <= max_value && vis[v] == 0) ? 1 : 0;
                    acc0 += (dr == 0 && dc == 0) ? (prime * 2) : prime;
                }
            }
            out[r * cols] = acc0;
        }

        {
            const int c1 = cols - 1;
            int acc1 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                const int *row_ptr = grid + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c1 + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = row_ptr[cc];
                    int prime = (v >= 2 && v <= max_value && vis[v] == 0) ? 1 : 0;
                    acc1 += (dr == 0 && dc == 0) ? (prime * 2) : prime;
                }
            }
            out[r * cols + c1] = acc1;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *up_ptr = grid + (r - 1) * cols + (c - 1);
            const int *md_ptr = grid + r * cols + (c - 1);
            const int *dn_ptr = grid + (r + 1) * cols + (c - 1);

            vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            const vint32m1_t v2 = __riscv_vmv_v_x_i32m1(2, vl);

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(up_ptr, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, vis_u8, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v1, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(up_ptr + 1, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, vis_u8, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v1, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(up_ptr + 2, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, vis_u8, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v1, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(md_ptr, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, vis_u8, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v1, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(md_ptr + 1, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, vis_u8, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v2, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(md_ptr + 2, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, vis_u8, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v1, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(dn_ptr, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, vis_u8, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v1, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(dn_ptr + 1, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, vis_u8, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v1, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(dn_ptr + 2, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, vis_u8, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v1, vl);
            }

            __riscv_vse32_v_i32m1(out + r * cols + c, v_sum, vl);
            c += (int)vl;
        }
    }
}
