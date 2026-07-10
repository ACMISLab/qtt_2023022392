/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1295
 * Dataset record id: teacher::codenet_2e3a7b6b92f80b9e_variant_b::grounded_direct_v1
 * sample_id: codenet_2e3a7b6b92f80b9e_variant_b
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
void neighborhood_digit_density(const int *matrix, int rows, int cols, int *score) {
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
                            long long v = matrix[rr * cols + cc];
                            unsigned long long x = (v < 0) ? (unsigned long long)(-v) : (unsigned long long)v;
                            int digits = 1;
                            while (x >= 10ULL) {
                                x /= 10ULL;
                                digits++;
                            }
                            acc += digits;
                        }
                        cc++;
                    }
                }
                rr++;
            }
            score[r * cols + c] = acc;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_digit_density(const int *matrix, int rows, int cols, int *score)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int row_buf0[cols];
    int row_buf1[cols];
    int row_buf2[cols];
    int *prev_digits = row_buf0;
    int *curr_digits = row_buf1;
    int *next_digits = row_buf2;

    {
        const int *src = matrix;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);
            vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
            vint32m1_t abs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, sign, vl), sign, vl);
            vuint32m1_t abs_u = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);

            vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
            vbool32_t m;
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

            __riscv_vse32_v_i32m1((int32_t *)(curr_digits + c), digits, vl);
            c += (int)vl;
        }
    }

    if (rows > 1) {
        const int *src = matrix + cols;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);
            vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
            vint32m1_t abs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, sign, vl), sign, vl);
            vuint32m1_t abs_u = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);

            vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
            vbool32_t m;
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

            __riscv_vse32_v_i32m1((int32_t *)(next_digits + c), digits, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = score + r * cols;

        if (cols == 1) {
            int acc = 0;
            if (r > 0) {
                acc += prev_digits[0];
            }
            acc += curr_digits[0];
            if (r + 1 < rows) {
                acc += next_digits[0];
            }
            out_row[0] = acc;
        } else {
            int acc_left = 0;
            if (r > 0) {
                acc_left += prev_digits[0] + prev_digits[1];
            }
            acc_left += curr_digits[0] + curr_digits[1];
            if (r + 1 < rows) {
                acc_left += next_digits[0] + next_digits[1];
            }
            out_row[0] = acc_left;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

                if (r > 0) {
                    vint32m1_t t0 = __riscv_vle32_v_i32m1(prev_digits + c - 1, vl);
                    vint32m1_t t1 = __riscv_vle32_v_i32m1(prev_digits + c, vl);
                    vint32m1_t t2 = __riscv_vle32_v_i32m1(prev_digits + c + 1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, t0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, t1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
                }

                {
                    vint32m1_t m0 = __riscv_vle32_v_i32m1(curr_digits + c - 1, vl);
                    vint32m1_t m1 = __riscv_vle32_v_i32m1(curr_digits + c, vl);
                    vint32m1_t m2 = __riscv_vle32_v_i32m1(curr_digits + c + 1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
                }

                if (r + 1 < rows) {
                    vint32m1_t b0 = __riscv_vle32_v_i32m1(next_digits + c - 1, vl);
                    vint32m1_t b1 = __riscv_vle32_v_i32m1(next_digits + c, vl);
                    vint32m1_t b2 = __riscv_vle32_v_i32m1(next_digits + c + 1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
                }

                __riscv_vse32_v_i32m1(out_row + c, sum, vl);
                c += (int)vl;
            }

            int last = cols - 1;
            int acc_right = 0;
            if (r > 0) {
                acc_right += prev_digits[last - 1] + prev_digits[last];
            }
            acc_right += curr_digits[last - 1] + curr_digits[last];
            if (r + 1 < rows) {
                acc_right += next_digits[last - 1] + next_digits[last];
            }
            out_row[last] = acc_right;
        }

        if (r + 1 < rows) {
            int *tmp = prev_digits;
            prev_digits = curr_digits;
            curr_digits = next_digits;
            next_digits = tmp;

            if (r + 2 < rows) {
                const int *src = matrix + (r + 2) * cols;
                for (int c = 0; c < cols; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);
                    vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                    vint32m1_t abs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, sign, vl), sign, vl);
                    vuint32m1_t abs_u = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);

                    vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                    vbool32_t m;
                    m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10u, vl);
                    digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100u, vl);
                    digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000u, vl);
                    digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10000u, vl);
                    digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100000u, vl);
                    digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000000u, vl);
                    digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10000000u, vl);
                    digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100000000u, vl);
                    digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000000000u, vl);
                    digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(next_digits + c), digits, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
