/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4382
 * Dataset record id: teacher::codenet_a907bb86dd028cd8_variant_b::grounded_direct_v1
 * sample_id: codenet_a907bb86dd028cd8_variant_b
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
void mirror_neighborhood_accumulate(const int *src, int *dst, int rows, int cols, int stride) {
    int r, c, dr, dc;
    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int mirrored_c = cols - 1 - c;
            int acc = 0;
            int count = 0;

            for (dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (dc = -1; dc <= 1; ++dc) {
                    int cc = mirrored_c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    acc += src[rr * stride + cc];
                    ++count;
                }
            }

            dst[r * stride + c] = acc / (count > 0 ? count : 1);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mirror_neighborhood_accumulate(const int *src, int *dst, int rows, int cols, int stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const ptrdiff_t neg_byte_stride = -(ptrdiff_t)sizeof(int);

    for (int r = 0; r < rows; ++r) {
        int rr_lo = r - 1;
        int rr_hi = r + 1;
        if (rr_lo < 0) rr_lo = 0;
        if (rr_hi >= rows) rr_hi = rows - 1;

        if (cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int mirrored_c = cols - 1 - c;
                int acc = 0;
                int count = 0;
                for (int rr = rr_lo; rr <= rr_hi; ++rr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = mirrored_c + dc;
                        if (cc < 0 || cc >= cols) continue;
                        acc += src[rr * stride + cc];
                        ++count;
                    }
                }
                dst[r * stride + c] = acc / (count > 0 ? count : 1);
            }
            continue;
        }

        {
            int c = 0;
            int mirrored_c = cols - 1 - c;
            int acc = 0;
            int count = 0;
            for (int rr = rr_lo; rr <= rr_hi; ++rr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = mirrored_c + dc;
                    if (cc < 0 || cc >= cols) continue;
                    acc += src[rr * stride + cc];
                    ++count;
                }
            }
            dst[r * stride + c] = acc / (count > 0 ? count : 1);
        }

        {
            int c = 1;
            int interior_end = cols - 1;
            int row_count = rr_hi - rr_lo + 1;
            int denom = row_count * 3;

            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                for (int rr = rr_lo; rr <= rr_hi; ++rr) {
                    int row_base = rr * stride;

                    const int *p0 = src + row_base + (cols - 1 - c - 1);
                    vint32m1_t v0 = __riscv_vlse32_v_i32m1(p0, neg_byte_stride, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v0, vl);

                    const int *p1 = src + row_base + (cols - 1 - c);
                    vint32m1_t v1 = __riscv_vlse32_v_i32m1(p1, neg_byte_stride, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v1, vl);

                    const int *p2 = src + row_base + (cols - 1 - c + 1);
                    vint32m1_t v2 = __riscv_vlse32_v_i32m1(p2, neg_byte_stride, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v2, vl);
                }

                vint32m1_t vout = __riscv_vdiv_vx_i32m1(vacc, denom, vl);
                __riscv_vse32_v_i32m1(dst + r * stride + c, vout, vl);

                c += (int)vl;
            }
        }

        {
            int c = cols - 1;
            int mirrored_c = cols - 1 - c;
            int acc = 0;
            int count = 0;
            for (int rr = rr_lo; rr <= rr_hi; ++rr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = mirrored_c + dc;
                    if (cc < 0 || cc >= cols) continue;
                    acc += src[rr * stride + cc];
                    ++count;
                }
            }
            dst[r * stride + c] = acc / (count > 0 ? count : 1);
        }
    }
}
