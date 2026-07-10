/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0592
 * Dataset record id: teacher::codenet_2343be69933cdcd8_variant_b::minimal_main_loop_v1
 * sample_id: codenet_2343be69933cdcd8_variant_b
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
void normalize_comma_tiles(const char *src, char *dst, int *neighbor_count, int rows, int cols) {
    if (src == 0 || dst == 0 || neighbor_count == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int br, bc, r, c;
    for (br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += 8) {
            int c_end = bc + 8;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                int base = r * cols;
                for (c = bc; c < c_end; ++c) {
                    int idx = base + c;
                    char ch = src[idx];
                    dst[idx] = (ch == ',') ? ' ' : ch;
                }
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int sum = 0;
            int rr, cc;

            for (rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols || (rr == r && cc == c)) {
                        continue;
                    }
                    sum += (src[rr * cols + cc] == ',') ? 1 : 0;
                }
            }

            neighbor_count[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void normalize_comma_tiles(const char *src, char *dst, int *neighbor_count, int rows, int cols)
{
    if (src == 0 || dst == 0 || neighbor_count == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    {
        const uint8_t *src_u8 = (const uint8_t *)(const void *)src;
        uint8_t *dst_u8 = (uint8_t *)(void *)dst;
        size_t n = (size_t)rows * (size_t)cols;
        size_t i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e8m1(n - i);
            vuint8m1_t v = __riscv_vle8_v_u8m1(src_u8 + i, vl);
            vbool8_t mcomma = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)',', vl);
            vuint8m1_t vspace = __riscv_vmv_v_x_u8m1((uint8_t)' ', vl);
            vuint8m1_t outv = __riscv_vmerge_vvm_u8m1(v, vspace, mcomma, vl);
            __riscv_vse8_v_u8m1(dst_u8 + i, outv, vl);
            i += vl;
        }
    }

    int r, c;

    int prev_buf[cols];
    int curr_buf[cols];
    int next_buf[cols];
    int *prev = prev_buf;
    int *curr = curr_buf;
    int *next = next_buf;
    int *tmp;

    for (c = 0; c < cols; ++c) {
        prev[c] = 0;
        curr[c] = (src[c] == ',') ? 1 : 0;
    }

    if (rows > 1) {
        int base1 = cols;
        for (c = 0; c < cols; ++c) {
            next[c] = (src[base1 + c] == ',') ? 1 : 0;
        }
    } else {
        for (c = 0; c < cols; ++c) {
            next[c] = 0;
        }
    }

    for (r = 0; r < rows; ++r) {
        int base = r * cols;

        if (r > 0 && r + 1 < rows && cols > 2) {
            int sum_left = prev[0] + prev[1] + curr[1] + next[0] + next[1];
            neighbor_count[base] = sum_left;

            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t vtop_l = __riscv_vle32_v_i32m1(prev + c - 1, vl);
                vint32m1_t vtop_c = __riscv_vle32_v_i32m1(prev + c, vl);
                vint32m1_t vtop_r = __riscv_vle32_v_i32m1(prev + c + 1, vl);
                vint32m1_t vmid_l = __riscv_vle32_v_i32m1(curr + c - 1, vl);
                vint32m1_t vmid_r = __riscv_vle32_v_i32m1(curr + c + 1, vl);
                vint32m1_t vbot_l = __riscv_vle32_v_i32m1(next + c - 1, vl);
                vint32m1_t vbot_c = __riscv_vle32_v_i32m1(next + c, vl);
                vint32m1_t vbot_r = __riscv_vle32_v_i32m1(next + c + 1, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop_l, vtop_c, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vtop_r, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vmid_l, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vmid_r, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vbot_l, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vbot_c, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vbot_r, vl);

                __riscv_vse32_v_i32m1(neighbor_count + base + c, vsum, vl);
                c += (int)vl;
            }

            int right = cols - 1;
            int sum_right = prev[right - 1] + prev[right] + curr[right - 1] +
                            next[right - 1] + next[right];
            neighbor_count[base + right] = sum_right;
        } else {
            for (c = 0; c < cols; ++c) {
                int sum = 0;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                int cc;

                if (r > 0) {
                    for (cc = c0; cc <= c1; ++cc) {
                        sum += prev[cc];
                    }
                }

                for (cc = c0; cc <= c1; ++cc) {
                    if (cc != c) {
                        sum += curr[cc];
                    }
                }

                if (r + 1 < rows) {
                    for (cc = c0; cc <= c1; ++cc) {
                        sum += next[cc];
                    }
                }

                neighbor_count[base + c] = sum;
            }
        }

        if (r + 1 < rows) {
            tmp = prev;
            prev = curr;
            curr = next;
            next = tmp;

            if (r + 2 < rows) {
                int nbase = (r + 2) * cols;
                for (c = 0; c < cols; ++c) {
                    next[c] = (src[nbase + c] == ',') ? 1 : 0;
                }
            } else {
                for (c = 0; c < cols; ++c) {
                    next[c] = 0;
                }
            }
        }
    }
}
