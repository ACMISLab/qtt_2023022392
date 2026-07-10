/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4131
 * Dataset record id: teacher::codenet_9e74ac0ca6b35d64_variant_b::grounded_direct_v1
 * sample_id: codenet_9e74ac0ca6b35d64_variant_b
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
void diffuse_scale_with_carry(const int *src, int *dst, int rows, int cols, int stride, int factor, int base)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || factor < 0 || base <= 1) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r * stride + c] = 0;
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int r = br; r < r_end; ++r) {
            for (int block_right = cols - 1; block_right >= 0; block_right -= 8) {
                int block_left = block_right - 7;
                if (block_left < 0) {
                    block_left = 0;
                }

                long long carry = 0;
                for (int c = block_right; c >= block_left; --c) {
                    long long acc = src[r * stride + c];
                    if (r > 0) {
                        acc += src[(r - 1) * stride + c];
                    }
                    if (r + 1 < rows) {
                        acc += src[(r + 1) * stride + c];
                    }
                    if (c > 0) {
                        acc += src[r * stride + (c - 1)];
                    }
                    if (c + 1 < cols) {
                        acc += src[r * stride + (c + 1)];
                    }

                    long long temp = acc * (long long)factor + dst[r * stride + c] + carry;
                    dst[r * stride + c] = (int)(temp % base);
                    carry = temp / base;
                }

                int c = block_left - 1;
                while (carry > 0 && c >= 0) {
                    long long temp = (long long)dst[r * stride + c] + carry;
                    dst[r * stride + c] = (int)(temp % base);
                    carry = temp / base;
                    --c;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void diffuse_scale_with_carry(const int *src, int *dst, int rows, int cols, int stride, int factor, int base)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || factor < 0 || base <= 1) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int *out = dst + (ptrdiff_t)r * (ptrdiff_t)stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out + c, vzero, vl);
            c += (int)vl;
        }
    }

    const unsigned long long ubase = (unsigned long long)base;
    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int r = br; r < r_end; ++r) {
            const int *row = src + (ptrdiff_t)r * (ptrdiff_t)stride;
            const int *row_up = (r > 0) ? (src + (ptrdiff_t)(r - 1) * (ptrdiff_t)stride) : 0;
            const int *row_dn = (r + 1 < rows) ? (src + (ptrdiff_t)(r + 1) * (ptrdiff_t)stride) : 0;
            int *out = dst + (ptrdiff_t)r * (ptrdiff_t)stride;

            for (int block_right = cols - 1; block_right >= 0; block_right -= 8) {
                int block_left = block_right - 7;
                if (block_left < 0) {
                    block_left = 0;
                }

                const int count = block_right - block_left + 1;
                const size_t vl = __riscv_vsetvl_e32m1((size_t)count);

                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + block_left), vl);
                vint32m1_t vacc = vrow;
                if (row_up) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(row_up + block_left), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vup, vl);
                }
                if (row_dn) {
                    vint32m1_t vdn = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + block_left), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vdn, vl);
                }

                const int32_t left_fill = (block_left > 0) ? (int32_t)row[block_left - 1] : 0;
                const int32_t right_fill = (block_right + 1 < cols) ? (int32_t)row[block_right + 1] : 0;
                vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(vrow, left_fill, vl);
                vint32m1_t vright = __riscv_vslide1down_vx_i32m1(vrow, right_fill, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vleft, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vright, vl);

                vint64m2_t vprod = __riscv_vwmul_vx_i64m2(vacc, factor, vl);
                vint32m1_t vdst32 = __riscv_vle32_v_i32m1((const int32_t *)(out + block_left), vl);
                vint64m2_t vdst64 = __riscv_vwadd_vx_i64m2(vdst32, 0, vl);
                vint64m2_t vval64 = __riscv_vadd_vv_i64m2(vprod, vdst64, vl);

                vint64m2_t v = vval64;
                unsigned long long carry_out = 0;
                for (size_t iter = 0; iter < vl; ++iter) {
                    vint64m2_t q = __riscv_vdiv_vx_i64m2(v, (long long)base, vl);
                    vint64m2_t r = __riscv_vrem_vx_i64m2(v, (long long)base, vl);
                    carry_out += (unsigned long long)__riscv_vmv_x_s_i64m2_i64(q);
                    vint64m2_t qshift = __riscv_vslide1down_vx_i64m2(q, 0LL, vl);
                    v = __riscv_vadd_vv_i64m2(r, qshift, vl);
                }

                for (size_t lane = 0; lane < vl; ++lane) {
                    vint64m2_t vt = __riscv_vslidedown_vx_i64m2(v, lane, vl);
                    out[block_left + (int)lane] = (int)__riscv_vmv_x_s_i64m2_i64(vt);
                }

                long long carry = (long long)carry_out;

                int c = block_left - 1;
                while (carry > 0 && c >= 0) {
                    long long temp = (long long)out[c] + carry;
                    out[c] = (int)(temp % base);
                    carry = temp / base;
                    --c;
                }
            }
        }
    }
}
