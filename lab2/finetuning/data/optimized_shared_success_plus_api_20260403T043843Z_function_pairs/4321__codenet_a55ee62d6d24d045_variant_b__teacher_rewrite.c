/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4321
 * Dataset record id: teacher::codenet_a55ee62d6d24d045_variant_b::grounded_direct_v1
 * sample_id: codenet_a55ee62d6d24d045_variant_b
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
void matrix_neighbor_digit_accumulate(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int acc = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            int v = src[rr * src_stride + cc];
                            unsigned int mag = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                            int digits = 1;
                            while (mag >= 10U) {
                                mag /= 10U;
                                digits++;
                            }
                            acc += digits;
                        }
                        cc++;
                    }
                }
                rr++;
            }
            dst[r * dst_stride + c] = acc;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_neighbor_digit_accumulate(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int buf_a[cols];
    int buf_b[cols];
    int buf_c[cols];
    int *prev_row = buf_a;
    int *cur_row = buf_b;
    int *next_row = buf_c;

    int c0 = 0;
    while (c0 < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prev_row + c0), z, vl);
        c0 += (int)vl;
    }

    int c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t abs_v = __riscv_vxor_vv_i32m1(v, sign, vl);
        abs_v = __riscv_vsub_vv_i32m1(abs_v, sign, vl);
        vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(abs_v);

        vuint32m1_t digits_m1 = __riscv_vmv_v_x_u32m1(0, vl);
        vbool32_t t;
        t = __riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl);
        digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
        t = __riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl);
        digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
        t = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl);
        digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
        t = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl);
        digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
        t = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl);
        digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
        t = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl);
        digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
        t = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl);
        digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
        t = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl);
        digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
        t = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl);
        digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);

        vuint32m1_t digits_u = __riscv_vadd_vx_u32m1(digits_m1, 1u, vl);
        vint32m1_t digits = __riscv_vreinterpret_v_u32m1_i32m1(digits_u);
        __riscv_vse32_v_i32m1((int32_t *)(cur_row + c), digits, vl);
        c += (int)vl;
    }

    if (rows > 1) {
        const int *s1 = src + src_stride;
        int c1 = 0;
        while (c1 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c1));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(s1 + c1), vl);

            vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
            vint32m1_t abs_v = __riscv_vxor_vv_i32m1(v, sign, vl);
            abs_v = __riscv_vsub_vv_i32m1(abs_v, sign, vl);
            vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(abs_v);

            vuint32m1_t digits_m1 = __riscv_vmv_v_x_u32m1(0, vl);
            vbool32_t t;
            t = __riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl);
            digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
            t = __riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl);
            digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
            t = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl);
            digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
            t = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl);
            digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
            t = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl);
            digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
            t = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl);
            digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
            t = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl);
            digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
            t = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl);
            digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
            t = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl);
            digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);

            vuint32m1_t digits_u = __riscv_vadd_vx_u32m1(digits_m1, 1u, vl);
            vint32m1_t digits = __riscv_vreinterpret_v_u32m1_i32m1(digits_u);
            __riscv_vse32_v_i32m1((int32_t *)(next_row + c1), digits, vl);
            c1 += (int)vl;
        }
    } else {
        int c1 = 0;
        while (c1 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c1));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(next_row + c1), z, vl);
            c1 += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + r * dst_stride;

        if (cols == 1) {
            drow[0] = prev_row[0] + cur_row[0] + next_row[0];
        } else {
            drow[0] = prev_row[0] + prev_row[1] + cur_row[0] + cur_row[1] + next_row[0] + next_row[1];

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t p_l = __riscv_vle32_v_i32m1((const int32_t *)(prev_row + c - 1), vl);
                vint32m1_t p_m = __riscv_vle32_v_i32m1((const int32_t *)(prev_row + c), vl);
                vint32m1_t p_r = __riscv_vle32_v_i32m1((const int32_t *)(prev_row + c + 1), vl);

                vint32m1_t c_l = __riscv_vle32_v_i32m1((const int32_t *)(cur_row + c - 1), vl);
                vint32m1_t c_m = __riscv_vle32_v_i32m1((const int32_t *)(cur_row + c), vl);
                vint32m1_t c_r = __riscv_vle32_v_i32m1((const int32_t *)(cur_row + c + 1), vl);

                vint32m1_t n_l = __riscv_vle32_v_i32m1((const int32_t *)(next_row + c - 1), vl);
                vint32m1_t n_m = __riscv_vle32_v_i32m1((const int32_t *)(next_row + c), vl);
                vint32m1_t n_r = __riscv_vle32_v_i32m1((const int32_t *)(next_row + c + 1), vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(p_l, p_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, p_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n_r, vl);

                __riscv_vse32_v_i32m1((int32_t *)(drow + c), sum, vl);
                c += (int)vl;
            }

            int last = cols - 1;
            drow[last] = prev_row[last - 1] + prev_row[last]
                       + cur_row[last - 1] + cur_row[last]
                       + next_row[last - 1] + next_row[last];
        }

        int *old_prev = prev_row;
        prev_row = cur_row;
        cur_row = next_row;
        next_row = old_prev;

        int rr = r + 2;
        if (rr < rows) {
            const int *srr = src + rr * src_stride;
            int c2 = 0;
            while (c2 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c2));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(srr + c2), vl);

                vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t abs_v = __riscv_vxor_vv_i32m1(v, sign, vl);
                abs_v = __riscv_vsub_vv_i32m1(abs_v, sign, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(abs_v);

                vuint32m1_t digits_m1 = __riscv_vmv_v_x_u32m1(0, vl);
                vbool32_t t;
                t = __riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl);
                digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
                t = __riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl);
                digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
                t = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl);
                digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
                t = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl);
                digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
                t = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl);
                digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
                t = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl);
                digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
                t = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl);
                digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
                t = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl);
                digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);
                t = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl);
                digits_m1 = __riscv_vadd_vx_u32m1_m(t, digits_m1, 1u, vl);

                vuint32m1_t digits_u = __riscv_vadd_vx_u32m1(digits_m1, 1u, vl);
                vint32m1_t digits = __riscv_vreinterpret_v_u32m1_i32m1(digits_u);
                __riscv_vse32_v_i32m1((int32_t *)(next_row + c2), digits, vl);
                c2 += (int)vl;
            }
        } else {
            int c2 = 0;
            while (c2 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c2));
                vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(next_row + c2), z, vl);
                c2 += (int)vl;
            }
        }
    }
}
