/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4979
 * Dataset record id: teacher::codenet_c2df037789ed955f_variant_b::grounded_direct_v1
 * sample_id: codenet_c2df037789ed955f_variant_b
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
void neighborhood_gcd_filter(const int *in, int *out, int rows, int cols, int stride) {
    if (!in || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int sum = 0;
            int cnt = 0;
            int rr = r0;
            while (rr <= r1) {
                int cc = c0;
                while (cc <= c1) {
                    sum += in[rr * stride + cc];
                    cnt++;
                    cc++;
                }
                rr++;
            }

            int mean = sum / cnt;
            int a = in[r * stride + c];
            int b = mean;

            if (a < 0) a = -a;
            if (b < 0) b = -b;

            while (b != 0) {
                int d = a % b;
                a = b;
                b = d;
            }

            out[r * stride + c] = in[r * stride + c] + a;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_gcd_filter(const int *in, int *out, int rows, int cols, int stride)
{
    if (!in || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    if (in == out || rows < 3 || cols < 3) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                int sum = 0;
                int cnt = 0;
                int rr = r0;
                while (rr <= r1) {
                    int cc = c0;
                    while (cc <= c1) {
                        sum += in[rr * stride + cc];
                        cnt++;
                        cc++;
                    }
                    rr++;
                }

                int mean = sum / cnt;
                int a = in[r * stride + c];
                int b = mean;

                if (a < 0) a = -a;
                if (b < 0) b = -b;

                while (b != 0) {
                    int d = a % b;
                    a = b;
                    b = d;
                }

                out[r * stride + c] = in[r * stride + c] + a;
                c++;
            }
            r++;
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int r = 0;
        int r0 = r;
        int r1 = r + 1;
        int c0 = (c > 0) ? (c - 1) : c;
        int c1 = (c + 1 < cols) ? (c + 1) : c;

        int sum = 0;
        int cnt = 0;
        for (int rr = r0; rr <= r1; ++rr) {
            for (int cc = c0; cc <= c1; ++cc) {
                sum += in[rr * stride + cc];
                cnt++;
            }
        }

        int mean = sum / cnt;
        int a = in[r * stride + c];
        int b = mean;
        if (a < 0) a = -a;
        if (b < 0) b = -b;
        while (b != 0) {
            int d = a % b;
            a = b;
            b = d;
        }
        out[r * stride + c] = in[r * stride + c] + a;
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = c;
            int c1 = c + 1;

            int sum = 0;
            int cnt = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += in[rr * stride + cc];
                    cnt++;
                }
            }

            int mean = sum / cnt;
            int a = in[r * stride + c];
            int b = mean;
            if (a < 0) a = -a;
            if (b < 0) b = -b;
            while (b != 0) {
                int d = a % b;
                a = b;
                b = d;
            }
            out[r * stride + c] = in[r * stride + c] + a;
        }

        const int32_t *top = (const int32_t *)(in + (r - 1) * stride);
        const int32_t *mid = (const int32_t *)(in + r * stride);
        const int32_t *bot = (const int32_t *)(in + (r + 1) * stride);
        int32_t *out_row = (int32_t *)(out + r * stride);

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t t0 = __riscv_vle32_v_i32m1(top + c - 1, vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(top + c, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(top + c + 1, vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1(mid + c - 1, vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(mid + c, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + c + 1, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(bot + c - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(bot + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + c + 1, vl);

            vint32m1_t s = __riscv_vadd_vv_i32m1(t0, t1, vl);
            s = __riscv_vadd_vv_i32m1(s, t2, vl);
            s = __riscv_vadd_vv_i32m1(s, m0, vl);
            s = __riscv_vadd_vv_i32m1(s, m1, vl);
            s = __riscv_vadd_vv_i32m1(s, m2, vl);
            s = __riscv_vadd_vv_i32m1(s, b0, vl);
            s = __riscv_vadd_vv_i32m1(s, b1, vl);
            s = __riscv_vadd_vv_i32m1(s, b2, vl);

            vint32m1_t mean = __riscv_vdiv_vx_i32m1(s, 9, vl);

            vbool32_t m_orig_neg = __riscv_vmslt_vx_i32m1_b32(m1, 0, vl);
            vbool32_t m_mean_neg = __riscv_vmslt_vx_i32m1_b32(mean, 0, vl);

            vint32m1_t orig_abs = __riscv_vmerge_vvm_i32m1(m1, __riscv_vneg_v_i32m1(m1, vl), m_orig_neg, vl);
            vint32m1_t mean_abs = __riscv_vmerge_vvm_i32m1(mean, __riscv_vneg_v_i32m1(mean, vl), m_mean_neg, vl);

            vint32m1_t a = orig_abs;
            vint32m1_t b = mean_abs;
            vbool32_t active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            while (__riscv_vcpop_m_b32(active, vl) != 0) {
                vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, a, b, vl);
                a = __riscv_vmerge_vvm_i32m1(a, b, active, vl);
                b = __riscv_vmerge_vvm_i32m1(b, rem, active, vl);
                active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            }

            vint32m1_t outv = __riscv_vadd_vv_i32m1(m1, a, vl);
            __riscv_vse32_v_i32m1(out_row + c, outv, vl);

            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = c_last - 1;
            int c1 = c_last;

            int sum = 0;
            int cnt = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += in[rr * stride + cc];
                    cnt++;
                }
            }

            int mean = sum / cnt;
            int a = in[r * stride + c_last];
            int b = mean;
            if (a < 0) a = -a;
            if (b < 0) b = -b;
            while (b != 0) {
                int d = a % b;
                a = b;
                b = d;
            }
            out[r * stride + c_last] = in[r * stride + c_last] + a;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int r = rows - 1;
        int r0 = r - 1;
        int r1 = r;
        int c0 = (c > 0) ? (c - 1) : c;
        int c1 = (c + 1 < cols) ? (c + 1) : c;

        int sum = 0;
        int cnt = 0;
        for (int rr = r0; rr <= r1; ++rr) {
            for (int cc = c0; cc <= c1; ++cc) {
                sum += in[rr * stride + cc];
                cnt++;
            }
        }

        int mean = sum / cnt;
        int a = in[r * stride + c];
        int b = mean;
        if (a < 0) a = -a;
        if (b < 0) b = -b;
        while (b != 0) {
            int d = a % b;
            a = b;
            b = d;
        }
        out[r * stride + c] = in[r * stride + c] + a;
    }
}
