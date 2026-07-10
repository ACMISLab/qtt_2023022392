/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7116
 * Dataset record id: teacher::codenet_d64178a6fa7f1e6c_variant_b::grounded_direct_v1
 * sample_id: codenet_d64178a6fa7f1e6c_variant_b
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
int neighborhood_digit_count_sum(const int *matrix, int rows, int cols, int stride, int *output, int output_stride) {
    if (!matrix || !output || rows < 3 || cols < 3 || stride < cols || output_stride < cols) {
        return 0;
    }

    int processed = 0;
    int r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    int v = matrix[rr * stride + cc];
                    unsigned int u = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;

                    int digits = 1;
                    while (u >= 10u) {
                        u /= 10u;
                        digits++;
                    }

                    sum += digits;
                    cc++;
                }
                rr++;
            }

            output[r * output_stride + c] = sum;
            processed++;
            c++;
        }
        r++;
    }

    return processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_digit_count_sum(const int *matrix, int rows, int cols, int stride, int *output, int output_stride)
{
    if (!matrix || !output || rows < 3 || cols < 3 || stride < cols || output_stride < cols) {
        return 0;
    }

    int processed = 0;
    for (int r = 1; r < rows - 1; ++r) {
        const int *row_prev = matrix + (r - 1) * stride;
        const int *row_cur = matrix + r * stride;
        const int *row_next = matrix + (r + 1) * stride;
        int *out_row = output + r * output_stride;

        int c = 1;
        while (c < cols - 1) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_prev + c - 1, vl);
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
                vint32m1_t v_abs = __riscv_vsub_vv_i32m1(x, sign, vl);
                vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(v_abs);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, digits, vl);
            }

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_prev + c, vl);
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
                vint32m1_t v_abs = __riscv_vsub_vv_i32m1(x, sign, vl);
                vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(v_abs);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, digits, vl);
            }

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_prev + c + 1, vl);
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
                vint32m1_t v_abs = __riscv_vsub_vv_i32m1(x, sign, vl);
                vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(v_abs);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, digits, vl);
            }

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_cur + c - 1, vl);
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
                vint32m1_t v_abs = __riscv_vsub_vv_i32m1(x, sign, vl);
                vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(v_abs);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, digits, vl);
            }

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_cur + c, vl);
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
                vint32m1_t v_abs = __riscv_vsub_vv_i32m1(x, sign, vl);
                vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(v_abs);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, digits, vl);
            }

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_cur + c + 1, vl);
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
                vint32m1_t v_abs = __riscv_vsub_vv_i32m1(x, sign, vl);
                vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(v_abs);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, digits, vl);
            }

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_next + c - 1, vl);
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
                vint32m1_t v_abs = __riscv_vsub_vv_i32m1(x, sign, vl);
                vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(v_abs);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, digits, vl);
            }

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_next + c, vl);
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
                vint32m1_t v_abs = __riscv_vsub_vv_i32m1(x, sign, vl);
                vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(v_abs);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, digits, vl);
            }

            {
                vint32m1_t v = __riscv_vle32_v_i32m1(row_next + c + 1, vl);
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
                vint32m1_t v_abs = __riscv_vsub_vv_i32m1(x, sign, vl);
                vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(v_abs);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, digits, vl);
            }

            __riscv_vse32_v_i32m1(out_row + c, sum, vl);
            c += (int)vl;
            processed += (int)vl;
        }
    }

    return processed;
}
