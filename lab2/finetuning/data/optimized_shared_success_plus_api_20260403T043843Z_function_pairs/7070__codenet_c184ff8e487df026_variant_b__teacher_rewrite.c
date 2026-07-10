/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7070
 * Dataset record id: teacher::codenet_c184ff8e487df026_variant_b::grounded_direct_v1
 * sample_id: codenet_c184ff8e487df026_variant_b
 * split: val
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
void parse_rows_and_neighborhood_sum(int rows, int cols,
                                     const char digits[rows][cols],
                                     int parsed_rows[rows],
                                     int neighborhood[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int value = 0;
        for (int c = 0; c < cols; ++c) {
            char ch = digits[r][c];
            int d = (ch >= '0' && ch <= '9') ? (ch - '0') : 0;
            value = value * 10 + d;
        }
        parsed_rows[r] = value;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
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
                    char ch = digits[rr][cc];
                    if (ch >= '0' && ch <= '9') {
                        sum += ch - '0';
                    }
                }
            }
            neighborhood[r][c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void parse_rows_and_neighborhood_sum(int rows, int cols, const char digits[rows][cols], int parsed_rows[rows], int neighborhood[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int value = 0;
        for (int c = 0; c < cols; ++c) {
            char ch = digits[r][c];
            int d = (ch >= '0' && ch <= '9') ? (ch - '0') : 0;
            value = value * 10 + d;
        }
        parsed_rows[r] = value;
    }

    for (int r = 0; r < rows; ++r) {
        int32_t row_prev[cols];
        int32_t row_curr[cols];
        int32_t row_next[cols];

        int c0 = 0;
        while (c0 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
            (void)__riscv_vsetvl_e8mf4(vl);
            vuint8mf4_t vzero8 = __riscv_vmv_v_x_u8mf4(0, vl);

            const unsigned char *p_curr = (const unsigned char *)&digits[r][c0];
            vuint8mf4_t ch_curr = __riscv_vle8_v_u8mf4(p_curr, vl);
            vuint8mf4_t sub_curr = __riscv_vsub_vx_u8mf4(ch_curr, (uint8_t)'0', vl);
            vbool32_t m_curr = __riscv_vmsleu_vx_u8mf4_b32(sub_curr, (uint8_t)9, vl);
            vuint8mf4_t dig_curr = __riscv_vmerge_vvm_u8mf4(vzero8, sub_curr, m_curr, vl);

            vuint8mf4_t dig_prev;
            if (r > 0) {
                const unsigned char *p_prev = (const unsigned char *)&digits[r - 1][c0];
                vuint8mf4_t ch_prev = __riscv_vle8_v_u8mf4(p_prev, vl);
                vuint8mf4_t sub_prev = __riscv_vsub_vx_u8mf4(ch_prev, (uint8_t)'0', vl);
                vbool32_t m_prev = __riscv_vmsleu_vx_u8mf4_b32(sub_prev, (uint8_t)9, vl);
                dig_prev = __riscv_vmerge_vvm_u8mf4(vzero8, sub_prev, m_prev, vl);
            } else {
                dig_prev = vzero8;
            }

            vuint8mf4_t dig_next;
            if (r + 1 < rows) {
                const unsigned char *p_next = (const unsigned char *)&digits[r + 1][c0];
                vuint8mf4_t ch_next = __riscv_vle8_v_u8mf4(p_next, vl);
                vuint8mf4_t sub_next = __riscv_vsub_vx_u8mf4(ch_next, (uint8_t)'0', vl);
                vbool32_t m_next = __riscv_vmsleu_vx_u8mf4_b32(sub_next, (uint8_t)9, vl);
                dig_next = __riscv_vmerge_vvm_u8mf4(vzero8, sub_next, m_next, vl);
            } else {
                dig_next = vzero8;
            }

            (void)__riscv_vsetvl_e32m1(vl);
            vuint32m1_t w_prev = __riscv_vzext_vf4_u32m1(dig_prev, vl);
            vuint32m1_t w_curr = __riscv_vzext_vf4_u32m1(dig_curr, vl);
            vuint32m1_t w_next = __riscv_vzext_vf4_u32m1(dig_next, vl);
            __riscv_vse32_v_u32m1((uint32_t *)&row_prev[c0], w_prev, vl);
            __riscv_vse32_v_u32m1((uint32_t *)&row_curr[c0], w_curr, vl);
            __riscv_vse32_v_u32m1((uint32_t *)&row_next[c0], w_next, vl);

            c0 += (int)vl;
        }

        if (cols == 1) {
            neighborhood[r][0] = (int)(row_prev[0] + row_curr[0] + row_next[0]);
            continue;
        }

        neighborhood[r][0] = (int)(row_prev[0] + row_prev[1] +
                                   row_curr[0] + row_curr[1] +
                                   row_next[0] + row_next[1]);

        neighborhood[r][cols - 1] = (int)(row_prev[cols - 2] + row_prev[cols - 1] +
                                          row_curr[cols - 2] + row_curr[cols - 1] +
                                          row_next[cols - 2] + row_next[cols - 1]);

        int c = 1;
        int remaining = cols - 2;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t sum = __riscv_vle32_v_i32m1(&row_prev[c - 1], vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(&row_prev[c], vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(&row_prev[c + 1], vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(&row_curr[c - 1], vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(&row_curr[c], vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(&row_curr[c + 1], vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(&row_next[c - 1], vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(&row_next[c], vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(&row_next[c + 1], vl), vl);

            __riscv_vse32_v_i32m1((int32_t *)&neighborhood[r][c], sum, vl);

            c += (int)vl;
            remaining -= (int)vl;
        }
    }
}
