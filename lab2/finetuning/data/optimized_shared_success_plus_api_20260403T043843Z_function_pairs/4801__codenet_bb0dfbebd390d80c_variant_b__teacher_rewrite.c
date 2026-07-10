/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4801
 * Dataset record id: teacher::codenet_bb0dfbebd390d80c_variant_b::grounded_direct_v1
 * sample_id: codenet_bb0dfbebd390d80c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void uppercase_grid_blocked_with_neighbor_score(const char *src, char *dst, int *score, int rows, int cols) {
    if (!src || !dst || !score || rows <= 0 || cols <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                const char *src_row = src + r * cols;
                char *dst_row = dst + r * cols;

                for (int c = bc; c < c_end; ++c) {
                    char ch = src_row[c];
                    if (ch >= 'a' && ch <= 'z') {
                        ch = (char)(ch - ('a' - 'A'));
                    }
                    dst_row[c] = ch;
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                const char *row_ptr = dst + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    char ch = row_ptr[cc];
                    if (ch >= 'A' && ch <= 'Z') {
                        sum += (int)(ch - 'A' + 1);
                    }
                }
            }

            score[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void uppercase_grid_blocked_with_neighbor_score(const char *src, char *dst, int *score, int rows, int cols)
{
    if (!src || !dst || !score || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const char *src_row = src + (size_t)r * (size_t)cols;
        char *dst_row = dst + (size_t)r * (size_t)cols;

        size_t c = 0;
        const size_t cols_sz = (size_t)cols;
        while (c < cols_sz) {
            size_t vl = __riscv_vsetvl_e8m1(cols_sz - c);

            vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(src_row + c), vl);
            vuint8m1_t v_diff = __riscv_vsub_vx_u8m1(v, (uint8_t)'a', vl);
            vbool8_t m_lower = __riscv_vmsltu_vx_u8m1_b8(v_diff, (uint8_t)26, vl);

            vuint8m1_t v_up = __riscv_vsub_vx_u8m1(v, (uint8_t)('a' - 'A'), vl);
            __riscv_vse8_v_u8m1((uint8_t *)(dst_row + c), v, vl);
            __riscv_vse8_v_u8m1_m(m_lower, (uint8_t *)(dst_row + c), v_up, vl);

            c += vl;
        }
    }

    int buf0[cols];
    int buf1[cols];
    int buf2[cols];
    int *h_prev = buf0;
    int *h_curr = buf1;
    int *h_next = buf2;

    {
        const char *row_ptr = dst;
        for (int c = 0; c < cols; ++c) {
            int center = 0, left = 0, right = 0;
            char ch = row_ptr[c];
            if (ch >= 'A' && ch <= 'Z') center = (int)(ch - 'A' + 1);
            if (c > 0) {
                ch = row_ptr[c - 1];
                if (ch >= 'A' && ch <= 'Z') left = (int)(ch - 'A' + 1);
            }
            if (c + 1 < cols) {
                ch = row_ptr[c + 1];
                if (ch >= 'A' && ch <= 'Z') right = (int)(ch - 'A' + 1);
            }
            h_curr[c] = left + center + right;
        }
    }

    if (rows > 1) {
        const char *row_ptr = dst + cols;
        for (int c = 0; c < cols; ++c) {
            int center = 0, left = 0, right = 0;
            char ch = row_ptr[c];
            if (ch >= 'A' && ch <= 'Z') center = (int)(ch - 'A' + 1);
            if (c > 0) {
                ch = row_ptr[c - 1];
                if (ch >= 'A' && ch <= 'Z') left = (int)(ch - 'A' + 1);
            }
            if (c + 1 < cols) {
                ch = row_ptr[c + 1];
                if (ch >= 'A' && ch <= 'Z') right = (int)(ch - 'A' + 1);
            }
            h_next[c] = left + center + right;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v0 = __riscv_vle32_v_i32m1(h_curr + c, vl);
            vint32m1_t vsum;

            if (rows == 1) {
                vsum = v0;
            } else if (r == 0) {
                vint32m1_t v1 = __riscv_vle32_v_i32m1(h_next + c, vl);
                vsum = __riscv_vadd_vv_i32m1(v0, v1, vl);
            } else if (r == rows - 1) {
                vint32m1_t v1 = __riscv_vle32_v_i32m1(h_prev + c, vl);
                vsum = __riscv_vadd_vv_i32m1(v0, v1, vl);
            } else {
                vint32m1_t v1 = __riscv_vle32_v_i32m1(h_prev + c, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(h_next + c, vl);
                vint32m1_t t = __riscv_vadd_vv_i32m1(v0, v1, vl);
                vsum = __riscv_vadd_vv_i32m1(t, v2, vl);
            }

            __riscv_vse32_v_i32m1(score + r * cols + c, vsum, vl);
            c += (int)vl;
        }

        if (r + 1 < rows) {
            int *tmp = h_prev;
            h_prev = h_curr;
            h_curr = h_next;
            h_next = tmp;

            if (r + 2 < rows) {
                const char *row_ptr = dst + (r + 2) * cols;
                for (int cc = 0; cc < cols; ++cc) {
                    int center = 0, left = 0, right = 0;
                    char ch = row_ptr[cc];
                    if (ch >= 'A' && ch <= 'Z') center = (int)(ch - 'A' + 1);
                    if (cc > 0) {
                        ch = row_ptr[cc - 1];
                        if (ch >= 'A' && ch <= 'Z') left = (int)(ch - 'A' + 1);
                    }
                    if (cc + 1 < cols) {
                        ch = row_ptr[cc + 1];
                        if (ch >= 'A' && ch <= 'Z') right = (int)(ch - 'A' + 1);
                    }
                    h_next[cc] = left + center + right;
                }
            }
        }
    }
}
