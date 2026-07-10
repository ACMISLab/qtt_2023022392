/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2477
 * Dataset record id: teacher::codenet_59a35120f5c848e7_variant_b::grounded_direct_v1
 * sample_id: codenet_59a35120f5c848e7_variant_b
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
int smooth_and_align_grid(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, int step)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || step <= 0) {
        return 0;
    }

    int adjusted = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long sum = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int *row_ptr = src + rr * src_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                    ++count;
                }
            }

            int avg = (int)(sum / count);
            int aligned;

            if (avg >= 0) {
                int rem = avg % step;
                aligned = (rem == 0) ? avg : (avg + (step - rem));
            } else {
                int rem = (-avg) % step;
                aligned = (rem == 0) ? avg : (avg - (step - rem));
            }

            dst[r * dst_stride + c] = aligned;
            if (aligned != avg) {
                ++adjusted;
            }
        }
    }

    return adjusted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_and_align_grid(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, int step)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || step <= 0) {
        return 0;
    }

    int adjusted = 0;
    const long long step_ll = (long long)step;
    const long long step_m1_ll = step_ll - 1LL;

    for (int r = 0; r < rows; ++r) {
        if (rows < 3 || cols < 3 || r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                long long sum = 0;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    const int *row_ptr = src + rr * src_stride;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += row_ptr[cc];
                        ++count;
                    }
                }

                int avg = (int)(sum / (long long)count);
                int aligned;
                if (avg >= 0) {
                    int rem = avg % step;
                    aligned = (rem == 0) ? avg : (avg + (step - rem));
                } else {
                    int rem = (-avg) % step;
                    aligned = (rem == 0) ? avg : (avg - (step - rem));
                }

                dst[r * dst_stride + c] = aligned;
                if (aligned != avg) {
                    ++adjusted;
                }
            }
            continue;
        }

        {
            int c = 0;
            long long sum = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                const int *row_ptr = src + rr * src_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                    ++count;
                }
            }

            int avg = (int)(sum / (long long)count);
            int aligned;
            if (avg >= 0) {
                int rem = avg % step;
                aligned = (rem == 0) ? avg : (avg + (step - rem));
            } else {
                int rem = (-avg) % step;
                aligned = (rem == 0) ? avg : (avg - (step - rem));
            }

            dst[r * dst_stride + c] = aligned;
            if (aligned != avg) {
                ++adjusted;
            }
        }

        const int *row_m1 = src + (r - 1) * src_stride;
        const int *row_0 = src + r * src_stride;
        const int *row_p1 = src + (r + 1) * src_stride;
        int *dst_row = dst + r * dst_stride;

        for (int c = 1; c < cols - 1;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t v0 = __riscv_vle32_v_i32m1(row_m1 + (c - 1), vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1(row_m1 + (c + 1), vl);
            vint32m1_t v3 = __riscv_vle32_v_i32m1(row_0 + (c - 1), vl);
            vint32m1_t v4 = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t v5 = __riscv_vle32_v_i32m1(row_0 + (c + 1), vl);
            vint32m1_t v6 = __riscv_vle32_v_i32m1(row_p1 + (c - 1), vl);
            vint32m1_t v7 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t v8 = __riscv_vle32_v_i32m1(row_p1 + (c + 1), vl);

            vint64m2_t vsum = __riscv_vwadd_vx_i64m2(v0, 0, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(v1, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(v2, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(v3, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(v4, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(v5, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(v6, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(v7, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(v8, 0, vl), vl);

            vint64m2_t vavg64 = __riscv_vdiv_vx_i64m2(vsum, (long long)9, vl);
            vint32m1_t vavg32 = __riscv_vnsra_wx_i32m1(vavg64, 0, vl);

            const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
            vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vavg32, 0, vl);

            vint64m2_t vpos_t = __riscv_vadd_vx_i64m2(vavg64, step_m1_ll, vl);
            vint64m2_t vpos_q = __riscv_vdiv_vx_i64m2(vpos_t, step_ll, vl);
            vint64m2_t vpos_al = __riscv_vmul_vx_i64m2(vpos_q, step_ll, vl);

            vint64m2_t vneg = __riscv_vsub_vv_i64m2(vzero64, vavg64, vl);
            vint64m2_t vneg_t = __riscv_vadd_vx_i64m2(vneg, step_m1_ll, vl);
            vint64m2_t vneg_q = __riscv_vdiv_vx_i64m2(vneg_t, step_ll, vl);
            vint64m2_t vneg_mag = __riscv_vmul_vx_i64m2(vneg_q, step_ll, vl);
            vint64m2_t vneg_al = __riscv_vsub_vv_i64m2(vzero64, vneg_mag, vl);

            vint64m2_t valigned64 = __riscv_vmerge_vvm_i64m2(vneg_al, vpos_al, m_ge0, vl);
            vint32m1_t valigned32 = __riscv_vnsra_wx_i32m1(valigned64, 0, vl);

            __riscv_vse32_v_i32m1(dst_row + c, valigned32, vl);

            vbool32_t m_adj = __riscv_vmsne_vv_i32m1_b32(valigned32, vavg32, vl);
            adjusted += (int)__riscv_vcpop_m_b32(m_adj, vl);

            c += (int)vl;
        }

        {
            int c = cols - 1;
            long long sum = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                const int *row_ptr = src + rr * src_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                    ++count;
                }
            }

            int avg = (int)(sum / (long long)count);
            int aligned;
            if (avg >= 0) {
                int rem = avg % step;
                aligned = (rem == 0) ? avg : (avg + (step - rem));
            } else {
                int rem = (-avg) % step;
                aligned = (rem == 0) ? avg : (avg - (step - rem));
            }

            dst[r * dst_stride + c] = aligned;
            if (aligned != avg) {
                ++adjusted;
            }
        }
    }

    return adjusted;
}
