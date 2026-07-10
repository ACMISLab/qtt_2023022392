/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0505
 * Dataset record id: teacher::codenet_0ec78cbb40f8e947_variant_b::grounded_direct_v1
 * sample_id: codenet_0ec78cbb40f8e947_variant_b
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
int neighborhood_accumulate_with_carry(const int *src, int *dst, int rows, int cols, int base) {
    if (!src || !dst || rows <= 0 || cols <= 0 || base <= 1) {
        return 0;
    }

    int carry = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = carry;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                int row_base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += src[row_base + cc];
                }
            }

            int reduced = sum % base;
            if (reduced < 0) {
                reduced += base;
            }
            dst[r * cols + c] = reduced;
            carry = (sum - reduced) / base;
        }
    }

    return carry;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_accumulate_with_carry(const int *src, int *dst, int rows, int cols, int base)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || base <= 1) {
        return 0;
    }

    int carry = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row_prev = (r > 0) ? (src + (r - 1) * cols) : (const int *)0;
        const int *row_cur = src + r * cols;
        const int *row_next = (r + 1 < rows) ? (src + (r + 1) * cols) : (const int *)0;
        int *out = dst + r * cols;

        if (cols == 1) {
            int local = row_cur[0];
            if (row_prev) local += row_prev[0];
            if (row_next) local += row_next[0];

            int sum = local + carry;
            int reduced = sum % base;
            if (reduced < 0) {
                reduced += base;
            }
            out[0] = reduced;
            carry = (sum - reduced) / base;
            continue;
        }

        {
            int local_left = row_cur[0] + row_cur[1];
            if (row_prev) local_left += row_prev[0] + row_prev[1];
            if (row_next) local_left += row_next[0] + row_next[1];

            int sum = local_left + carry;
            int reduced = sum % base;
            if (reduced < 0) {
                reduced += base;
            }
            out[0] = reduced;
            carry = (sum - reduced) / base;
        }

        int c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            if (row_prev) {
                vint32m1_t v0 = __riscv_vle32_v_i32m1(row_prev + c - 1, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(row_prev + c, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(row_prev + c + 1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v0, v1, vl), v2, vl), vl);
            }

            {
                vint32m1_t v0 = __riscv_vle32_v_i32m1(row_cur + c - 1, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(row_cur + c, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(row_cur + c + 1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v0, v1, vl), v2, vl), vl);
            }

            if (row_next) {
                vint32m1_t v0 = __riscv_vle32_v_i32m1(row_next + c - 1, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(row_next + c, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(row_next + c + 1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v0, v1, vl), v2, vl), vl);
            }

            for (size_t lane = 0; lane < vl; ++lane) {
                int neigh = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vsum, lane, vl));
                int sum = neigh + carry;
                int reduced = sum % base;
                if (reduced < 0) {
                    reduced += base;
                }
                out[c + (int)lane] = reduced;
                carry = (sum - reduced) / base;
            }

            c += (int)vl;
        }

        {
            int last = cols - 1;
            int local_right = row_cur[last - 1] + row_cur[last];
            if (row_prev) local_right += row_prev[last - 1] + row_prev[last];
            if (row_next) local_right += row_next[last - 1] + row_next[last];

            int sum = local_right + carry;
            int reduced = sum % base;
            if (reduced < 0) {
                reduced += base;
            }
            out[last] = reduced;
            carry = (sum - reduced) / base;
        }
    }

    return carry;
}
