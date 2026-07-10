/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6931
 * Dataset record id: teacher::codenet_85addc37a387bfb6_variant_b::grounded_direct_v1
 * sample_id: codenet_85addc37a387bfb6_variant_b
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
int block_neighbor_digit_blend(const int *src, int *dst, int rows, int cols) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int checksum = 0;
    int br = 0;

    while (br < rows) {
        int bc = 0;
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        while (bc < cols) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int local_sum = 0;
                    int rr = r - 1;

                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    local_sum += src[rr * cols + cc];
                                }
                                cc += 1;
                            }
                        }
                        rr += 1;
                    }

                    int t = r + c + rows + cols;
                    int digits = 0;
                    while (t) {
                        t /= 10;
                        digits += 1;
                    }
                    if (digits == 0) {
                        digits = 1;
                    }

                    dst[r * cols + c] = local_sum / digits;
                    checksum += dst[r * cols + c];
                    c += 1;
                }
                r += 1;
            }

            bc += 2;
        }

        br += 2;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighbor_digit_blend(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int checksum_scalar = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int local_sum = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) continue;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) continue;
                        local_sum += src[rr * cols + cc];
                    }
                }

                int t = r + c + rows + cols;
                int digits = 0;
                while (t) {
                    t /= 10;
                    digits += 1;
                }
                if (digits == 0) digits = 1;

                int out = local_sum / digits;
                dst[r * cols + c] = out;
                checksum_scalar += out;
            }
            continue;
        }

        {
            int c = 0;
            int local_sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) continue;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) continue;
                    local_sum += src[rr * cols + cc];
                }
            }
            int t = r + c + rows + cols;
            int digits = 0;
            while (t) {
                t /= 10;
                digits += 1;
            }
            if (digits == 0) digits = 1;
            int out = local_sum / digits;
            dst[r * cols + c] = out;
            checksum_scalar += out;
        }

        {
            int c_right = cols - 1;
            int local_sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) continue;
                for (int cc = c_right - 1; cc <= c_right + 1; ++cc) {
                    if (cc < 0 || cc >= cols) continue;
                    local_sum += src[rr * cols + cc];
                }
            }
            int t = r + c_right + rows + cols;
            int digits = 0;
            while (t) {
                t /= 10;
                digits += 1;
            }
            if (digits == 0) digits = 1;
            int out = local_sum / digits;
            dst[r * cols + c_right] = out;
            checksum_scalar += out;
        }

        const int *row_m1 = src + (r - 1) * cols;
        const int *row_0 = src + r * cols;
        const int *row_p1 = src + (r + 1) * cols;

        const int base = r + rows + cols;
        int c = 1;

        while (c < cols - 1) {
            int t0 = base + c;
            int digits = 0;
            int tmp = t0;
            while (tmp) {
                tmp /= 10;
                digits += 1;
            }
            if (digits == 0) digits = 1;

            long long next_pow10 = 1;
            for (int p = 0; p < digits; ++p) next_pow10 *= 10;
            long long next_change_c = next_pow10 - (long long)base;

            int seg_end = cols - 1;
            if (next_change_c > (long long)c && next_change_c < (long long)seg_end) {
                seg_end = (int)next_change_c;
            }
            int seg_len = seg_end - c;
            if (seg_len <= 0) seg_len = 1;

            int cc = c;
            int rem = seg_len;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

                vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + cc - 1), vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + cc), vl);
                vint32m1_t v02 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + cc + 1), vl);
                vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + cc - 1), vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + cc), vl);
                vint32m1_t v12 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + cc + 1), vl);
                vint32m1_t v20 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + cc - 1), vl);
                vint32m1_t v21 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + cc), vl);
                vint32m1_t v22 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + cc + 1), vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

                vint32m1_t vout = __riscv_vdiv_vx_i32m1(vsum, digits, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + cc), vout, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vout, vl);

                cc += (int)vl;
                rem -= (int)vl;
            }

            c += seg_len;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return checksum_scalar + __riscv_vmv_x_s_i32m1_i32(vsum);
}
