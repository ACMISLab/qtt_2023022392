/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0354
 * Dataset record id: teacher::codenet_0497cb88d94b0838_variant_b::grounded_direct_v1
 * sample_id: codenet_0497cb88d94b0838_variant_b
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
long long block_gcd_aggregate(const long long *input, int rows, int cols, int in_stride, long long *output, int out_stride) {
    long long checksum = 0;
    int r = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            if (r + 1 < rows && c + 1 < cols) {
                long long a = input[r * in_stride + c];
                long long b = input[r * in_stride + (c + 1)];
                long long d = input[(r + 1) * in_stride + c];
                long long e = input[(r + 1) * in_stride + (c + 1)];
                long long g = (a < 0) ? -a : a;
                long long v1 = (b < 0) ? -b : b;
                long long v2 = (d < 0) ? -d : d;
                long long v3 = (e < 0) ? -e : e;
                int k = 0;

                while (k < 3) {
                    long long x = (k == 0) ? v1 : (k == 1 ? v2 : v3);
                    if (g == 0) {
                        g = x;
                    } else if (x != 0) {
                        long long u = g;
                        long long v = x;
                        while (v != 0) {
                            long long t = u % v;
                            u = v;
                            v = t;
                        }
                        g = u;
                    }
                    k++;
                }

                {
                    long long sum = a + b + d + e;
                    long long outv = (g != 0) ? (sum / g) : 0;
                    output[r * out_stride + c] = outv;
                    checksum += outv;
                }
            } else {
                long long outv = input[r * in_stride + c];
                output[r * out_stride + c] = outv;
                checksum += outv;
            }
            c++;
        }
        r++;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long block_gcd_aggregate(const long long *input, int rows, int cols, int in_stride, long long *output, int out_stride)
{
    long long checksum = 0;
    int r = 0;

    while (r + 1 < rows) {
        const long long *row0 = input + (ptrdiff_t)r * (ptrdiff_t)in_stride;
        const long long *row1 = input + (ptrdiff_t)(r + 1) * (ptrdiff_t)in_stride;
        long long *out_row = output + (ptrdiff_t)r * (ptrdiff_t)out_stride;

        int c = 0;
        const int limit = cols - 1;
        while (c < limit) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - c));

            vint64m1_t va = __riscv_vle64_v_i64m1((const int64_t *)(row0 + c), vl);
            vint64m1_t vb = __riscv_vle64_v_i64m1((const int64_t *)(row0 + c + 1), vl);
            vint64m1_t vd = __riscv_vle64_v_i64m1((const int64_t *)(row1 + c), vl);
            vint64m1_t ve = __riscv_vle64_v_i64m1((const int64_t *)(row1 + c + 1), vl);

            vint64m1_t vsum = __riscv_vadd_vv_i64m1(va, vb, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vd, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, ve, vl);

            vbool64_t mneg_a = __riscv_vmslt_vx_i64m1_b64(va, 0, vl);
            vbool64_t mneg_b = __riscv_vmslt_vx_i64m1_b64(vb, 0, vl);
            vbool64_t mneg_d = __riscv_vmslt_vx_i64m1_b64(vd, 0, vl);
            vbool64_t mneg_e = __riscv_vmslt_vx_i64m1_b64(ve, 0, vl);
            vint64m1_t va_neg = __riscv_vneg_v_i64m1(va, vl);
            vint64m1_t vb_neg = __riscv_vneg_v_i64m1(vb, vl);
            vint64m1_t vd_neg = __riscv_vneg_v_i64m1(vd, vl);
            vint64m1_t ve_neg = __riscv_vneg_v_i64m1(ve, vl);
            vint64m1_t va_abs_i = __riscv_vmerge_vvm_i64m1(va, va_neg, mneg_a, vl);
            vint64m1_t vb_abs_i = __riscv_vmerge_vvm_i64m1(vb, vb_neg, mneg_b, vl);
            vint64m1_t vd_abs_i = __riscv_vmerge_vvm_i64m1(vd, vd_neg, mneg_d, vl);
            vint64m1_t ve_abs_i = __riscv_vmerge_vvm_i64m1(ve, ve_neg, mneg_e, vl);

            vuint64m1_t vg = __riscv_vreinterpret_v_i64m1_u64m1(va_abs_i);
            vuint64m1_t vx = __riscv_vreinterpret_v_i64m1_u64m1(vb_abs_i);

            for (int pass = 0; pass < 3; ++pass) {
                vuint64m1_t u = vg;
                vuint64m1_t v = vx;
                vbool64_t m = __riscv_vmsne_vx_u64m1_b64(v, 0, vl);
                while (__riscv_vcpop_m_b64(m, vl) != 0) {
                    vuint64m1_t t = __riscv_vremu_vv_u64m1(u, v, vl);
                    vuint64m1_t u_new = __riscv_vmerge_vvm_u64m1(u, v, m, vl);
                    vuint64m1_t v_new = __riscv_vmerge_vvm_u64m1(v, t, m, vl);
                    u = u_new;
                    v = v_new;
                    m = __riscv_vmsne_vx_u64m1_b64(v, 0, vl);
                }
                vg = u;

                if (pass == 0) {
                    vx = __riscv_vreinterpret_v_i64m1_u64m1(vd_abs_i);
                } else if (pass == 1) {
                    vx = __riscv_vreinterpret_v_i64m1_u64m1(ve_abs_i);
                }
            }

            vbool64_t m_gnz = __riscv_vmsne_vx_u64m1_b64(vg, 0, vl);
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vg_i = __riscv_vreinterpret_v_u64m1_i64m1(vg);
            vint64m1_t vq = __riscv_vdiv_vv_i64m1(vsum, vg_i, vl);
            vint64m1_t vout = __riscv_vmerge_vvm_i64m1(vzero, vq, m_gnz, vl);
            __riscv_vse64_v_i64m1((int64_t *)(out_row + c), vout, vl);

            vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vout, acc0, vl);
            int64_t partial[1];
            __riscv_vse64_v_i64m1(partial, red, 1);
            checksum += (long long)partial[0];

            c += (int)vl;
        }

        if (cols > 0) {
            long long outv = row0[cols - 1];
            out_row[cols - 1] = outv;
            checksum += outv;
        }

        r++;
    }

    if (r < rows) {
        int c = 0;
        const long long *in_row = input + (ptrdiff_t)r * (ptrdiff_t)in_stride;
        long long *out_row = output + (ptrdiff_t)r * (ptrdiff_t)out_stride;

        while (c < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
            vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(in_row + c), vl);
            __riscv_vse64_v_i64m1((int64_t *)(out_row + c), v, vl);

            vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(v, acc0, vl);
            int64_t partial[1];
            __riscv_vse64_v_i64m1(partial, red, 1);
            checksum += (long long)partial[0];

            c += (int)vl;
        }
    }

    return checksum;
}
