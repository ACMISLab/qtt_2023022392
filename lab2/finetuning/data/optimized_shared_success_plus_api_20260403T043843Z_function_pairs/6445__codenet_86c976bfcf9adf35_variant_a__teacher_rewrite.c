/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6445
 * Dataset record id: teacher::codenet_86c976bfcf9adf35_variant_a::profile_specialized_v1
 * sample_id: codenet_86c976bfcf9adf35_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_int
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
int build_conditional_strided_sequence(const int *operations, int op_len, const int *source, int source_len, int *output, int out_cap, int stride, long long *reduction)
{
    int end = 0;
    long long acc = 0;

    if (!operations || !source || !output || op_len <= 0 || source_len <= 0 || out_cap <= 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < op_len; ++i) {
        int op = operations[i];
        if (op < 0) {
            long long rollback = -(long long)op;
            if (rollback > end) {
                rollback = end;
            }
            end -= (int)rollback;
            continue;
        }

        long long raw = (long long)op + (long long)i * (long long)stride;
        int idx = (int)(raw % source_len);
        if (idx < 0) {
            idx += source_len;
        }

        long long v = source[idx];
        if ((v & 1LL) == 0LL) {
            v += (long long)(op & 15);
        } else {
            v -= (long long)(op & 7);
        }
        if (v > 2147483647LL) {
            v = 2147483647LL;
        } else if (v < -2147483647LL - 1LL) {
            v = -2147483647LL - 1LL;
        }

        if (end < out_cap) {
            output[end++] = (int)v;
        }
    }

    for (int i = 0; i < end; i += stride) {
        long long mag = output[i] >= 0 ? (long long)output[i] : -(long long)output[i];
        if (((i / stride) & 1) == 0) {
            acc += mag;
        } else {
            acc -= mag;
        }
    }

    if (reduction) {
        *reduction = acc;
    }
    return end;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_conditional_strided_sequence(const int *operations, int op_len, const int *source, int source_len, int *output, int out_cap, int stride, long long *reduction)
{
    int end = 0;
    long long acc = 0;

    if (!operations || !source || !output || op_len <= 0 || source_len <= 0 || out_cap <= 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < op_len; ++i) {
        int op = operations[i];
        if (op < 0) {
            long long rollback = -(long long)op;
            if (rollback > end) {
                rollback = end;
            }
            end -= (int)rollback;
            continue;
        }

        long long raw = (long long)op + (long long)i * (long long)stride;
        int idx = (int)(raw % source_len);
        if (idx < 0) {
            idx += source_len;
        }

        long long v = (long long)source[idx];
        if ((v & 1LL) == 0LL) {
            v += (long long)(op & 15);
        } else {
            v -= (long long)(op & 7);
        }
        if (v > 2147483647LL) {
            v = 2147483647LL;
        } else if (v < -2147483647LL - 1LL) {
            v = -2147483647LL - 1LL;
        }

        if (end < out_cap) {
            output[end++] = (int)v;
        }
    }

    if (end > 0) {
        int count = (end + stride - 1) / stride;
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)count);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
        long bstride = (long)stride * (long)sizeof(int);

        int k = 0;
        while (k < count) {
            size_t vl = __riscv_vsetvl_e32mf2((size_t)(count - k));
            const int *base = output + (long long)k * (long long)stride;
            vint32mf2_t vout32 = __riscv_vlse32_v_i32mf2((const int32_t *)base, bstride, vl);
            vint64m1_t vout64 = __riscv_vsext_vf2_i64m1(vout32, vl);

            vint64m1_t vneg = __riscv_vneg_v_i64m1(vout64, vl);
            vint64m1_t vabs = __riscv_vmax_vv_i64m1(vout64, vneg, vl);

            vuint32mf2_t vid = __riscv_vid_v_u32mf2(vl);
            vuint32mf2_t vphase = __riscv_vadd_vx_u32mf2(vid, (unsigned int)k, vl);
            vuint32mf2_t vpar = __riscv_vand_vx_u32mf2(vphase, 1, vl);
            vint32mf2_t par_i32 = __riscv_vreinterpret_v_u32mf2_i32mf2(vpar);
            vint32mf2_t par2 = __riscv_vsll_vx_i32mf2(par_i32, 1, vl);
            vint32mf2_t one = __riscv_vmv_v_x_i32mf2(1, vl);
            vint32mf2_t sign32 = __riscv_vsub_vv_i32mf2(one, par2, vl);
            vint64m1_t sign64 = __riscv_vsext_vf2_i64m1(sign32, vl);

            vint64m1_t vsigned = __riscv_vmul_vv_i64m1(vabs, sign64, vl);
            vacc = __riscv_vadd_vv_i64m1(vacc, vsigned, vl);

            k += (int)vl;
        }

        vint64m1_t init = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vacc, init, vlmax);
        int64_t tmp = 0;
        __riscv_vse64_v_i64m1(&tmp, red, 1);
        acc = (long long)tmp;
    }

    if (reduction) {
        *reduction = acc;
    }
    return end;
}
