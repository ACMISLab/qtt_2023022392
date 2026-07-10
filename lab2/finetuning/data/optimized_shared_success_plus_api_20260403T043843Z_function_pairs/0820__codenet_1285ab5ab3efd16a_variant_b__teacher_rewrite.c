/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0820
 * Dataset record id: teacher::codenet_1285ab5ab3efd16a_variant_b::grounded_direct_v1
 * sample_id: codenet_1285ab5ab3efd16a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int smooth_and_factor_bias(const int *src, int *dst, int rows, int cols, int stride) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int r = 0;
    int written = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * stride + c;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[idx] = src[idx];
            } else {
                int sum = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        sum += src[rr * stride + cc];
                        cc++;
                    }
                    rr++;
                }

                int center = src[idx];
                int n = center >= 0 ? center : -center;
                n += 2;

                int d = 2;
                int penalty = 0;
                while (d <= 9 && n % d == 0) {
                    penalty += d;
                    n /= d;
                    d++;
                }

                dst[idx] = (sum - center - penalty) / 8;
                written++;
            }
            c++;
        }
        r++;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_and_factor_bias(const int *src, int *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int written = 0;

    int c0 = 0;
    while (c0 < cols) {
        dst[c0] = src[c0];
        c0++;
    }

    int r = 1;
    while (r < rows - 1) {
        const int *row_prev = src + (r - 1) * stride;
        const int *row_cur = src + r * stride;
        const int *row_next = src + (r + 1) * stride;
        int *dst_row = dst + r * stride;

        dst_row[0] = row_cur[0];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row_prev + c - 1, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row_prev + c, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row_prev + c + 1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row_cur + c - 1, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row_cur + c, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row_cur + c + 1, vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(row_next + c - 1, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row_next + c, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row_next + c + 1, vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v02, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(v10, v11, vl);
            s1 = __riscv_vadd_vv_i32m1(s1, v12, vl);
            vint32m1_t s2 = __riscv_vadd_vv_i32m1(v20, v21, vl);
            s2 = __riscv_vadd_vv_i32m1(s2, v22, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s2, vl);

            vint32m1_t sign = __riscv_vsra_vx_i32m1(v11, 31, vl);
            vint32m1_t abs11 = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v11, sign, vl), sign, vl);
            vint32m1_t vn = __riscv_vadd_vx_i32m1(abs11, 2, vl);

            vint32m1_t vpen = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t cont = __riscv_vmseq_vv_i32m1_b32(vn, vn, vl);

            for (int d = 2; d <= 9; ++d) {
                vint32m1_t rem = __riscv_vrem_vx_i32m1(vn, d, vl);
                vbool32_t div_ok = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
                cont = __riscv_vmand_mm_b32(cont, div_ok, vl);
                vpen = __riscv_vadd_vx_i32m1_m(cont, vpen, d, vl);
                vn = __riscv_vdiv_vx_i32m1_m(cont, vn, d, vl);
            }

            vint32m1_t tmp = __riscv_vsub_vv_i32m1(sum, v11, vl);
            tmp = __riscv_vsub_vv_i32m1(tmp, vpen, vl);
            vint32m1_t out = __riscv_vdiv_vx_i32m1(tmp, 8, vl);
            __riscv_vse32_v_i32m1(dst_row + c, out, vl);

            written += (int)vl;
            c += (int)vl;
        }

        dst_row[cols - 1] = row_cur[cols - 1];
        r++;
    }

    if (rows > 1) {
        int base = (rows - 1) * stride;
        int c = 0;
        while (c < cols) {
            dst[base + c] = src[base + c];
            c++;
        }
    }

    return written;
}
