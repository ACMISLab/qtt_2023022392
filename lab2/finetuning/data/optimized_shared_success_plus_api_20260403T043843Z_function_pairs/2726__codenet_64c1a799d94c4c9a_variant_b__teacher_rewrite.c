/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2726
 * Dataset record id: teacher::codenet_64c1a799d94c4c9a_variant_b::grounded_direct_v1
 * sample_id: codenet_64c1a799d94c4c9a_variant_b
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
int prime_neighborhood_accumulate(
    const int *matrix,
    int rows,
    int cols,
    int max_value,
    unsigned char *is_prime,
    int *prime_values,
    int *out)
{
    int p = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    if (max_value < 2) {
        for (int i = 0; i < rows * cols; ++i) {
            out[i] = 0;
        }
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; i <= max_value; ++i) {
        if (is_prime[i]) {
            prime_values[p++] = i;
            for (int j = i + i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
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
                    int sum = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }

                        int base = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }

                            int v = matrix[base + nc];
                            if (v >= 2 && v <= max_value && is_prime[v]) {
                                sum += v;
                            }
                        }
                    }

                    out[r * cols + c] = sum;
                }
            }
        }
    }

    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_neighborhood_accumulate(const int *matrix, int rows, int cols, int max_value, unsigned char *is_prime, int *prime_values, int *out)
{
    int p = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    if (max_value < 2) {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out + i, vz, vl);
            i += (int)vl;
        }
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; i <= max_value; ++i) {
        if (is_prime[i]) {
            prime_values[p++] = i;
            for (int j = i + i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int base = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        int v = matrix[base + nc];
                        if (v >= 2 && v <= max_value && is_prime[v]) {
                            sum += v;
                        }
                    }
                }
                out[r * cols + c] = sum;
            }
        }
        return p;
    }

    for (int c = 0; c < cols; ++c) {
        int sum_top = 0;
        int sum_bot = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            int nr_top = dr;
            if (nr_top >= 0 && nr_top < rows) {
                int base_top = nr_top * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc >= 0 && nc < cols) {
                        int v = matrix[base_top + nc];
                        if (v >= 2 && v <= max_value && is_prime[v]) {
                            sum_top += v;
                        }
                    }
                }
            }

            int nr_bot = (rows - 1) + dr;
            if (nr_bot >= 0 && nr_bot < rows) {
                int base_bot = nr_bot * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc >= 0 && nc < cols) {
                        int v = matrix[base_bot + nc];
                        if (v >= 2 && v <= max_value && is_prime[v]) {
                            sum_bot += v;
                        }
                    }
                }
            }
        }

        out[c] = sum_top;
        out[(rows - 1) * cols + c] = sum_bot;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;

        int sum_left = 0;
        int sum_right = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = r + dr;
            int base = nr * cols;

            for (int dc = -1; dc <= 1; ++dc) {
                int nc_left = dc;
                if (nc_left >= 0 && nc_left < cols) {
                    int v = matrix[base + nc_left];
                    if (v >= 2 && v <= max_value && is_prime[v]) {
                        sum_left += v;
                    }
                }

                int nc_right = (cols - 1) + dc;
                if (nc_right >= 0 && nc_right < cols) {
                    int v = matrix[base + nc_right];
                    if (v >= 2 && v <= max_value && is_prime[v]) {
                        sum_right += v;
                    }
                }
            }
        }

        out[row_base] = sum_left;
        out[row_base + cols - 1] = sum_right;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *up_ptr = matrix + (r - 1) * cols + (c - 1);
            const int *md_ptr = matrix + r * cols + (c - 1);
            const int *dn_ptr = matrix + (r + 1) * cols + (c - 1);

            vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(up_ptr, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, is_prime, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(up_ptr + 1, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, is_prime, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(up_ptr + 2, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, is_prime, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(md_ptr, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, is_prime, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(md_ptr + 1, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, is_prime, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(md_ptr + 2, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, is_prime, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(dn_ptr, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, is_prime, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(dn_ptr + 1, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, is_prime, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1(dn_ptr + 2, vl);
                vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
                vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(v);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, is_prime, idx, vl);
                vbool32_t m_prime = __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vl), vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m_prime, v_sum, v, vl);
            }

            __riscv_vse32_v_i32m1(out + row_base + c, v_sum, vl);

            c += (int)vl;
        }
    }

    return p;
}
