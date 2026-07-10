/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3490
 * Dataset record id: teacher::codenet_84ab68bebd5274cf_variant_b::grounded_direct_v1
 * sample_id: codenet_84ab68bebd5274cf_variant_b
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
int smooth_and_count_peaks(const int *src, int *dst, int rows, int cols, int stride) {
    int peaks = 0;
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;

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
                    sum += src[rr * stride + cc];
                    ++count;
                }
            }

            int filtered = sum / count;
            dst[r * stride + c] = filtered;

            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1 && filtered > src[r * stride + c]) {
                ++peaks;
            }
        }
    }

    return peaks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_and_count_peaks(const int *src, int *dst, int rows, int cols, int stride)
{
    int peaks = 0;
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vpeaks = vzero;

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int count = 0;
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
                        sum += src[rr * stride + cc];
                        ++count;
                    }
                }
                {
                    int filtered = sum / count;
                    dst[r * stride + c] = filtered;
                }
            }
            continue;
        }

        {
            const int *row_prev = src + (r - 1) * stride;
            const int *row_curr = src + r * stride;
            const int *row_next = src + (r + 1) * stride;
            int *dst_row = dst + r * stride;

            {
                int sum = row_prev[0] + row_prev[1] + row_curr[0] + row_curr[1] + row_next[0] + row_next[1];
                dst_row[0] = sum / 6;
            }

            int c = 1;
            int c_end = cols - 1;
            while (c + (int)vlmax <= c_end) {
                size_t vl = __riscv_vsetvl_e32m1(vlmax);

                vint32m1_t p0 = __riscv_vle32_v_i32m1(row_prev + (c - 1), vl);
                vint32m1_t p1 = __riscv_vle32_v_i32m1(row_prev + c, vl);
                vint32m1_t p2 = __riscv_vle32_v_i32m1(row_prev + (c + 1), vl);
                vint32m1_t q0 = __riscv_vle32_v_i32m1(row_curr + (c - 1), vl);
                vint32m1_t q1 = __riscv_vle32_v_i32m1(row_curr + c, vl);
                vint32m1_t q2 = __riscv_vle32_v_i32m1(row_curr + (c + 1), vl);
                vint32m1_t n0 = __riscv_vle32_v_i32m1(row_next + (c - 1), vl);
                vint32m1_t n1 = __riscv_vle32_v_i32m1(row_next + c, vl);
                vint32m1_t n2 = __riscv_vle32_v_i32m1(row_next + (c + 1), vl);

                vint32m1_t sumv = __riscv_vadd_vv_i32m1(p0, p1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p2, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, q0, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, q1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, q2, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, n0, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, n1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, n2, vl);

                vint32m1_t filtered = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
                __riscv_vse32_v_i32m1(dst_row + c, filtered, vl);

                vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(filtered, q1, vl);
                vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_gt, vl);
                vpeaks = __riscv_vadd_vv_i32m1(vpeaks, vinc, vl);

                c += (int)vl;
            }

            for (; c < c_end; ++c) {
                int sum = row_prev[c - 1] + row_prev[c] + row_prev[c + 1] + row_curr[c - 1] + row_curr[c] +
                          row_curr[c + 1] + row_next[c - 1] + row_next[c] + row_next[c + 1];
                int filtered = sum / 9;
                dst_row[c] = filtered;
                if (filtered > row_curr[c]) {
                    ++peaks;
                }
            }

            {
                int sum = row_prev[cols - 2] + row_prev[cols - 1] + row_curr[cols - 2] + row_curr[cols - 1] +
                          row_next[cols - 2] + row_next[cols - 1];
                dst_row[cols - 1] = sum / 6;
            }
        }
    }

    {
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vpeaks, vzero, vlmax);
        peaks += __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return peaks;
}
