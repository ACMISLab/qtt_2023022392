/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1130
 * Dataset record id: teacher::codenet_27d19ae61c4baaad_variant_b::grounded_direct_v1
 * sample_id: codenet_27d19ae61c4baaad_variant_b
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
void transform_neighbor_mod_inverse(const long long *src, long long *dst, int rows, int cols, int stride, long long mod) {
    int r = 0;

    if (rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    if (mod <= 1) {
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                dst[r * stride + c] = 0;
                c++;
            }
            r++;
        }
        return;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            long long acc = 0;
            int rr_start = (r > 0) ? (r - 1) : r;
            int rr_end = (r + 1 < rows) ? (r + 1) : r;
            int rr = rr_start;

            while (rr <= rr_end) {
                int cc_start = (c > 0) ? (c - 1) : c;
                int cc_end = (c + 1 < cols) ? (c + 1) : c;
                int cc = cc_start;

                while (cc <= cc_end) {
                    acc += src[rr * stride + cc];
                    cc++;
                }
                rr++;
            }

            {
                long long a = acc % mod;
                long long b = mod;
                long long u = 1;
                long long v = 0;

                if (a < 0) {
                    a += mod;
                }

                while (b != 0) {
                    long long t = a / b;
                    long long next_a = a - t * b;
                    long long next_u = u - t * v;
                    a = b;
                    b = next_a;
                    u = v;
                    v = next_u;
                }

                if (a == 1) {
                    long long inv = u % mod;
                    if (inv < 0) {
                        inv += mod;
                    }
                    dst[r * stride + c] = inv;
                } else {
                    dst[r * stride + c] = 0;
                }
            }

            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void transform_neighbor_mod_inverse(const long long *src, long long *dst, int rows, int cols, int stride, long long mod)
{
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    if (mod <= 1) {
        for (int r = 0; r < rows; r++) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vint64m1_t zeros = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)(dst + (size_t)r * (size_t)stride + (size_t)c), zeros, vl);
                c += (int)vl;
            }
        }
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                long long acc = 0;
                int rr_start = (r > 0) ? (r - 1) : r;
                int rr_end = (r + 1 < rows) ? (r + 1) : r;

                for (int rr = rr_start; rr <= rr_end; rr++) {
                    int cc_start = (c > 0) ? (c - 1) : c;
                    int cc_end = (c + 1 < cols) ? (c + 1) : c;
                    for (int cc = cc_start; cc <= cc_end; cc++) {
                        acc += src[(size_t)rr * (size_t)stride + (size_t)cc];
                    }
                }

                long long a = acc % mod;
                long long b = mod;
                long long u = 1;
                long long v = 0;

                if (a < 0) {
                    a += mod;
                }

                while (b != 0) {
                    long long t = a / b;
                    long long next_a = a - t * b;
                    long long next_u = u - t * v;
                    a = b;
                    b = next_a;
                    u = v;
                    v = next_u;
                }

                if (a == 1) {
                    long long inv = u % mod;
                    if (inv < 0) {
                        inv += mod;
                    }
                    dst[(size_t)r * (size_t)stride + (size_t)c] = inv;
                } else {
                    dst[(size_t)r * (size_t)stride + (size_t)c] = 0;
                }
            }
        }
        return;
    }

    const int64_t mod64 = (int64_t)mod;

    for (int r = 0; r < rows; r++) {
        if (r == 0 || r == (rows - 1)) {
            for (int c = 0; c < cols; c++) {
                long long acc = 0;
                int rr_start = (r > 0) ? (r - 1) : r;
                int rr_end = (r + 1 < rows) ? (r + 1) : r;

                for (int rr = rr_start; rr <= rr_end; rr++) {
                    int cc_start = (c > 0) ? (c - 1) : c;
                    int cc_end = (c + 1 < cols) ? (c + 1) : c;
                    for (int cc = cc_start; cc <= cc_end; cc++) {
                        acc += src[(size_t)rr * (size_t)stride + (size_t)cc];
                    }
                }

                long long a = acc % mod;
                long long b = mod;
                long long u = 1;
                long long v = 0;

                if (a < 0) {
                    a += mod;
                }

                while (b != 0) {
                    long long t = a / b;
                    long long next_a = a - t * b;
                    long long next_u = u - t * v;
                    a = b;
                    b = next_a;
                    u = v;
                    v = next_u;
                }

                if (a == 1) {
                    long long inv = u % mod;
                    if (inv < 0) {
                        inv += mod;
                    }
                    dst[(size_t)r * (size_t)stride + (size_t)c] = inv;
                } else {
                    dst[(size_t)r * (size_t)stride + (size_t)c] = 0;
                }
            }
            continue;
        }

        {
            int c = 0;
            long long acc = 0;
            int rr_start = r - 1;
            int rr_end = r + 1;

            for (int rr = rr_start; rr <= rr_end; rr++) {
                int cc_start = c;
                int cc_end = c + 1;
                for (int cc = cc_start; cc <= cc_end; cc++) {
                    acc += src[(size_t)rr * (size_t)stride + (size_t)cc];
                }
            }

            long long a = acc % mod;
            long long b = mod;
            long long u = 1;
            long long v = 0;

            if (a < 0) {
                a += mod;
            }

            while (b != 0) {
                long long t = a / b;
                long long next_a = a - t * b;
                long long next_u = u - t * v;
                a = b;
                b = next_a;
                u = v;
                v = next_u;
            }

            if (a == 1) {
                long long inv = u % mod;
                if (inv < 0) {
                    inv += mod;
                }
                dst[(size_t)r * (size_t)stride + 0] = inv;
            } else {
                dst[(size_t)r * (size_t)stride + 0] = 0;
            }
        }

        {
            int c = cols - 1;
            long long acc = 0;
            int rr_start = r - 1;
            int rr_end = r + 1;

            for (int rr = rr_start; rr <= rr_end; rr++) {
                int cc_start = c - 1;
                int cc_end = c;
                for (int cc = cc_start; cc <= cc_end; cc++) {
                    acc += src[(size_t)rr * (size_t)stride + (size_t)cc];
                }
            }

            long long a = acc % mod;
            long long b = mod;
            long long u = 1;
            long long v = 0;

            if (a < 0) {
                a += mod;
            }

            while (b != 0) {
                long long t = a / b;
                long long next_a = a - t * b;
                long long next_u = u - t * v;
                a = b;
                b = next_a;
                u = v;
                v = next_u;
            }

            if (a == 1) {
                long long inv = u % mod;
                if (inv < 0) {
                    inv += mod;
                }
                dst[(size_t)r * (size_t)stride + (size_t)c] = inv;
            } else {
                dst[(size_t)r * (size_t)stride + (size_t)c] = 0;
            }
        }

        int c = 1;
        while (c < (cols - 1)) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)((cols - 1) - c));

            const int64_t *row_m1 = (const int64_t *)(src + (size_t)(r - 1) * (size_t)stride + (size_t)c);
            const int64_t *row_0 = (const int64_t *)(src + (size_t)r * (size_t)stride + (size_t)c);
            const int64_t *row_p1 = (const int64_t *)(src + (size_t)(r + 1) * (size_t)stride + (size_t)c);

            vint64m1_t m1_l = __riscv_vle64_v_i64m1(row_m1 - 1, vl);
            vint64m1_t m1_m = __riscv_vle64_v_i64m1(row_m1, vl);
            vint64m1_t m1_r = __riscv_vle64_v_i64m1(row_m1 + 1, vl);

            vint64m1_t m0_l = __riscv_vle64_v_i64m1(row_0 - 1, vl);
            vint64m1_t m0_m = __riscv_vle64_v_i64m1(row_0, vl);
            vint64m1_t m0_r = __riscv_vle64_v_i64m1(row_0 + 1, vl);

            vint64m1_t p1_l = __riscv_vle64_v_i64m1(row_p1 - 1, vl);
            vint64m1_t p1_m = __riscv_vle64_v_i64m1(row_p1, vl);
            vint64m1_t p1_r = __riscv_vle64_v_i64m1(row_p1 + 1, vl);

            vint64m1_t acc_v = __riscv_vadd_vv_i64m1(m1_l, m1_m, vl);
            acc_v = __riscv_vadd_vv_i64m1(acc_v, m1_r, vl);
            acc_v = __riscv_vadd_vv_i64m1(acc_v, m0_l, vl);
            acc_v = __riscv_vadd_vv_i64m1(acc_v, m0_m, vl);
            acc_v = __riscv_vadd_vv_i64m1(acc_v, m0_r, vl);
            acc_v = __riscv_vadd_vv_i64m1(acc_v, p1_l, vl);
            acc_v = __riscv_vadd_vv_i64m1(acc_v, p1_m, vl);
            acc_v = __riscv_vadd_vv_i64m1(acc_v, p1_r, vl);

            vint64m1_t a_v = __riscv_vrem_vx_i64m1(acc_v, mod64, vl);
            vbool64_t a_neg = __riscv_vmslt_vx_i64m1_b64(a_v, 0, vl);
            a_v = __riscv_vadd_vx_i64m1_m(a_neg, a_v, mod64, vl);

            vint64m1_t b_v = __riscv_vmv_v_x_i64m1(mod64, vl);
            vint64m1_t u_v = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t v_v = __riscv_vmv_v_x_i64m1(0, vl);

            vbool64_t active = __riscv_vmsne_vx_i64m1_b64(b_v, 0, vl);
            while (__riscv_vcpop_m_b64(active, vl) > 0) {
                vint64m1_t t_v = __riscv_vdiv_vv_i64m1_m(active, a_v, b_v, vl);

                vint64m1_t tb_v = __riscv_vmul_vv_i64m1(t_v, b_v, vl);
                vint64m1_t next_a_v = __riscv_vsub_vv_i64m1(a_v, tb_v, vl);

                vint64m1_t tv_v = __riscv_vmul_vv_i64m1(t_v, v_v, vl);
                vint64m1_t next_u_v = __riscv_vsub_vv_i64m1(u_v, tv_v, vl);

                vint64m1_t new_a_v = __riscv_vmerge_vvm_i64m1(a_v, b_v, active, vl);
                vint64m1_t new_b_v = __riscv_vmerge_vvm_i64m1(b_v, next_a_v, active, vl);
                vint64m1_t new_u_v = __riscv_vmerge_vvm_i64m1(u_v, v_v, active, vl);
                vint64m1_t new_v_v = __riscv_vmerge_vvm_i64m1(v_v, next_u_v, active, vl);

                a_v = new_a_v;
                b_v = new_b_v;
                u_v = new_u_v;
                v_v = new_v_v;

                active = __riscv_vmsne_vx_i64m1_b64(b_v, 0, vl);
            }

            vbool64_t gcd1 = __riscv_vmseq_vx_i64m1_b64(a_v, 1, vl);

            vint64m1_t inv_v = __riscv_vrem_vx_i64m1(u_v, mod64, vl);
            vbool64_t inv_neg = __riscv_vmslt_vx_i64m1_b64(inv_v, 0, vl);
            inv_v = __riscv_vadd_vx_i64m1_m(inv_neg, inv_v, mod64, vl);

            vint64m1_t out_v = __riscv_vmv_v_x_i64m1(0, vl);
            out_v = __riscv_vmerge_vvm_i64m1(out_v, inv_v, gcd1, vl);

            __riscv_vse64_v_i64m1((int64_t *)(dst + (size_t)r * (size_t)stride + (size_t)c), out_v, vl);
            c += (int)vl;
        }
    }
}
