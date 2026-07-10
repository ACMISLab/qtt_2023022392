/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3162
 * Dataset record id: teacher::codenet_78072c1e9fcc49bd_variant_b::grounded_direct_v1
 * sample_id: codenet_78072c1e9fcc49bd_variant_b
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
void gcd_neighborhood_accumulate(const long long *a, const long long *b, long long *out, int rows, int cols, int stride) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * stride + c;
            long long m = a[idx];
            long long n = b[idx];
            if (m < 0) m = -m;
            if (n < 0) n = -n;

            while (n != 0) {
                long long t = m % n;
                m = n;
                n = t;
            }

            long long acc = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            acc += a[rr * stride + cc] - b[rr * stride + cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }

            out[idx] = m + acc;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void gcd_neighborhood_accumulate(const long long *a, const long long *b, long long *out,
                                 int rows, int cols, int stride)
{
    const int64_t *ai = (const int64_t *)a;
    const int64_t *bi = (const int64_t *)b;
    int64_t *oi = (int64_t *)out;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * stride + c;
                int64_t m = ai[idx];
                int64_t n = bi[idx];
                if (m < 0) m = -m;
                if (n < 0) n = -n;
                while (n != 0) {
                    int64_t t = m % n;
                    m = n;
                    n = t;
                }

                int64_t acc = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr >= 0 && rr < rows) {
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc >= 0 && cc < cols) {
                                int nidx = rr * stride + cc;
                                acc += ai[nidx] - bi[nidx];
                            }
                        }
                    }
                }
                oi[idx] = m + acc;
            }
            continue;
        }

        {
            int c = 0;
            int idx = r * stride + c;
            int64_t m = ai[idx];
            int64_t n = bi[idx];
            if (m < 0) m = -m;
            if (n < 0) n = -n;
            while (n != 0) {
                int64_t t = m % n;
                m = n;
                n = t;
            }
            int64_t acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr >= 0 && rr < rows) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc >= 0 && cc < cols) {
                            int nidx = rr * stride + cc;
                            acc += ai[nidx] - bi[nidx];
                        }
                    }
                }
            }
            oi[idx] = m + acc;
        }

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - c));

            int base_r0 = (r - 1) * stride + (c - 1);
            int base_r1 = r * stride + (c - 1);
            int base_r2 = (r + 1) * stride + (c - 1);

            vint64m1_t a00 = __riscv_vle64_v_i64m1(ai + base_r0, vl);
            vint64m1_t a01 = __riscv_vle64_v_i64m1(ai + base_r0 + 1, vl);
            vint64m1_t a02 = __riscv_vle64_v_i64m1(ai + base_r0 + 2, vl);
            vint64m1_t a10 = __riscv_vle64_v_i64m1(ai + base_r1, vl);
            vint64m1_t a11 = __riscv_vle64_v_i64m1(ai + base_r1 + 1, vl);
            vint64m1_t a12 = __riscv_vle64_v_i64m1(ai + base_r1 + 2, vl);
            vint64m1_t a20 = __riscv_vle64_v_i64m1(ai + base_r2, vl);
            vint64m1_t a21 = __riscv_vle64_v_i64m1(ai + base_r2 + 1, vl);
            vint64m1_t a22 = __riscv_vle64_v_i64m1(ai + base_r2 + 2, vl);

            vint64m1_t b00 = __riscv_vle64_v_i64m1(bi + base_r0, vl);
            vint64m1_t b01 = __riscv_vle64_v_i64m1(bi + base_r0 + 1, vl);
            vint64m1_t b02 = __riscv_vle64_v_i64m1(bi + base_r0 + 2, vl);
            vint64m1_t b10 = __riscv_vle64_v_i64m1(bi + base_r1, vl);
            vint64m1_t b11 = __riscv_vle64_v_i64m1(bi + base_r1 + 1, vl);
            vint64m1_t b12 = __riscv_vle64_v_i64m1(bi + base_r1 + 2, vl);
            vint64m1_t b20 = __riscv_vle64_v_i64m1(bi + base_r2, vl);
            vint64m1_t b21 = __riscv_vle64_v_i64m1(bi + base_r2 + 1, vl);
            vint64m1_t b22 = __riscv_vle64_v_i64m1(bi + base_r2 + 2, vl);

            vint64m1_t sum_a = __riscv_vadd_vv_i64m1(a00, a01, vl);
            sum_a = __riscv_vadd_vv_i64m1(sum_a, a02, vl);
            sum_a = __riscv_vadd_vv_i64m1(sum_a, a10, vl);
            sum_a = __riscv_vadd_vv_i64m1(sum_a, a11, vl);
            sum_a = __riscv_vadd_vv_i64m1(sum_a, a12, vl);
            sum_a = __riscv_vadd_vv_i64m1(sum_a, a20, vl);
            sum_a = __riscv_vadd_vv_i64m1(sum_a, a21, vl);
            sum_a = __riscv_vadd_vv_i64m1(sum_a, a22, vl);

            vint64m1_t sum_b = __riscv_vadd_vv_i64m1(b00, b01, vl);
            sum_b = __riscv_vadd_vv_i64m1(sum_b, b02, vl);
            sum_b = __riscv_vadd_vv_i64m1(sum_b, b10, vl);
            sum_b = __riscv_vadd_vv_i64m1(sum_b, b11, vl);
            sum_b = __riscv_vadd_vv_i64m1(sum_b, b12, vl);
            sum_b = __riscv_vadd_vv_i64m1(sum_b, b20, vl);
            sum_b = __riscv_vadd_vv_i64m1(sum_b, b21, vl);
            sum_b = __riscv_vadd_vv_i64m1(sum_b, b22, vl);

            vint64m1_t diff = __riscv_vsub_vv_i64m1(sum_a, sum_b, vl);

            vbool64_t ma_neg = __riscv_vmslt_vx_i64m1_b64(a11, 0, vl);
            vint64m1_t a11_neg = __riscv_vneg_v_i64m1(a11, vl);
            vint64m1_t m = __riscv_vmerge_vvm_i64m1(a11, a11_neg, ma_neg, vl);

            vbool64_t mb_neg = __riscv_vmslt_vx_i64m1_b64(b11, 0, vl);
            vint64m1_t b11_neg = __riscv_vneg_v_i64m1(b11, vl);
            vint64m1_t n = __riscv_vmerge_vvm_i64m1(b11, b11_neg, mb_neg, vl);

            while (1) {
                vbool64_t active = __riscv_vmsne_vx_i64m1_b64(n, 0, vl);
                if (__riscv_vcpop_m_b64(active, vl) == 0) break;
                vint64m1_t r = __riscv_vrem_vv_i64m1_m(active, m, n, vl);
                m = __riscv_vmerge_vvm_i64m1(m, n, active, vl);
                n = __riscv_vmerge_vvm_i64m1(n, r, active, vl);
            }

            vint64m1_t outv = __riscv_vadd_vv_i64m1(m, diff, vl);
            __riscv_vse64_v_i64m1(oi + r * stride + c, outv, vl);

            c += (int)vl;
        }

        {
            int c = cols - 1;
            int idx = r * stride + c;
            int64_t m = ai[idx];
            int64_t n = bi[idx];
            if (m < 0) m = -m;
            if (n < 0) n = -n;
            while (n != 0) {
                int64_t t = m % n;
                m = n;
                n = t;
            }
            int64_t acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr >= 0 && rr < rows) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc >= 0 && cc < cols) {
                            int nidx = rr * stride + cc;
                            acc += ai[nidx] - bi[nidx];
                        }
                    }
                }
            }
            oi[idx] = m + acc;
        }
    }
}
