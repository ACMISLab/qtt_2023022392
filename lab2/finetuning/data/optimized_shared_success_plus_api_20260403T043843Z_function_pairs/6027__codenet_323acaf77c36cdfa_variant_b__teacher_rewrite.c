/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6027
 * Dataset record id: teacher::codenet_323acaf77c36cdfa_variant_b::whitelist_strict_v1
 * sample_id: codenet_323acaf77c36cdfa_variant_b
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
void accumulate_digit_neighborhood(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride) {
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
                    int v = src[rr * src_stride + cc];
                    unsigned int t = (v < 0) ? ((unsigned int)(-(v + 1)) + 1u) : (unsigned int)v;
                    int digits = 1;
                    while (t >= 10u) {
                        t /= 10u;
                        ++digits;
                    }
                    sum += digits;
                }
            }
            dst[r * dst_stride + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_digit_neighborhood(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int buf0[cols];
    int buf1[cols];
    int buf2[cols];

    int *prev = buf0;
    int *cur = buf1;
    int *next = buf2;

    int prev_valid = 0;
    int next_valid = (rows > 1) ? 1 : 0;

    {
        const int *rowp = src;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c), vl);

            vint32m1_t sign = __riscv_vsra_vx_i32m1(vx, 31, vl);
            vint32m1_t xored = __riscv_vxor_vv_i32m1(vx, sign, vl);
            vint32m1_t abs_i = __riscv_vsub_vv_i32m1(xored, sign, vl);
            vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);

            vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
            vbool32_t m;
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

            __riscv_vse32_v_i32m1((int32_t *)(cur + c), digits, vl);
            c += (int)vl;
        }
    }

    if (next_valid) {
        const int *rowp = src + 1 * src_stride;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c), vl);

            vint32m1_t sign = __riscv_vsra_vx_i32m1(vx, 31, vl);
            vint32m1_t xored = __riscv_vxor_vv_i32m1(vx, sign, vl);
            vint32m1_t abs_i = __riscv_vsub_vv_i32m1(xored, sign, vl);
            vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);

            vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
            vbool32_t m;
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

            __riscv_vse32_v_i32m1((int32_t *)(next + c), digits, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int *top = prev_valid ? prev : (const int *)0;
        const int *mid = cur;
        const int *bot = next_valid ? next : (const int *)0;

        int *dst_row = dst + r * dst_stride;

        if (cols == 1) {
            int sum = mid[0];
            if (top) sum += top[0];
            if (bot) sum += bot[0];
            dst_row[0] = sum;
        } else if (cols == 2) {
            int sum_row_mid = mid[0] + mid[1];
            int sum = sum_row_mid;
            if (top) sum += top[0] + top[1];
            if (bot) sum += bot[0] + bot[1];
            dst_row[0] = sum;
            dst_row[1] = sum;
        } else {
            {
                int sum0 = mid[0] + mid[1];
                if (top) sum0 += top[0] + top[1];
                if (bot) sum0 += bot[0] + bot[1];
                dst_row[0] = sum0;
            }
            {
                int cl = cols - 1;
                int suml = mid[cl] + mid[cl - 1];
                if (top) suml += top[cl] + top[cl - 1];
                if (bot) suml += bot[cl] + bot[cl - 1];
                dst_row[cl] = suml;
            }

            int c = 1;
            while (c < cols - 1) {
                size_t avl = (size_t)(cols - 1 - c);
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vl);

                if (top) {
                    vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(top + c), vl);
                    vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(top + c - 1), vl);
                    vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(top + c + 1), vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(vc, vlft, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, vrgt, vl);
                    vtotal = __riscv_vadd_vv_i32m1(vtotal, vs, vl);
                }

                {
                    vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);
                    vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
                    vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(vc, vlft, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, vrgt, vl);
                    vtotal = __riscv_vadd_vv_i32m1(vtotal, vs, vl);
                }

                if (bot) {
                    vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(bot + c), vl);
                    vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(bot + c - 1), vl);
                    vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(bot + c + 1), vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(vc, vlft, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, vrgt, vl);
                    vtotal = __riscv_vadd_vv_i32m1(vtotal, vs, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vtotal, vl);
                c += (int)vl;
            }
        }

        if (r + 1 >= rows) {
            break;
        }

        int *old_prev = prev;
        prev = cur;
        cur = next;
        prev_valid = 1;

        if (r + 2 < rows) {
            next = old_prev;
            const int *rowp = src + (r + 2) * src_stride;
            for (int cc = 0; cc < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - cc));
                vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(rowp + cc), vl);

                vint32m1_t sign = __riscv_vsra_vx_i32m1(vx, 31, vl);
                vint32m1_t xored = __riscv_vxor_vv_i32m1(vx, sign, vl);
                vint32m1_t abs_i = __riscv_vsub_vv_i32m1(xored, sign, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);

                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

                __riscv_vse32_v_i32m1((int32_t *)(next + cc), digits, vl);
                cc += (int)vl;
            }
            next_valid = 1;
        } else {
            next = old_prev;
            next_valid = 0;
        }
    }
}
