/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0353
 * Dataset record id: teacher::codenet_0497cb88d94b0838_variant_a::grounded_direct_v1
 * sample_id: codenet_0497cb88d94b0838_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long reduce_stride_gcd_update(long long *arr, int n, int stride, long long cap) {
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (cap < 0) {
        cap = -cap;
    }

    int i = 0;
    long long g = 0;
    while (i < n) {
        long long x = *(arr + i);
        if (x < 0) {
            x = -x;
        }
        if (x != 0) {
            if (g == 0) {
                g = x;
            } else {
                long long a = g;
                long long b = x;
                while (b != 0) {
                    long long r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }
        i += stride;
    }

    long long reduced_sum = 0;
    i = 0;
    while (i < n) {
        long long *p = arr + i;
        if (g > 1 && (*p % g == 0)) {
            *p = *p / g;
        } else if (*p > cap) {
            *p = cap;
        } else if (*p < -cap) {
            *p = -cap;
        }
        reduced_sum += *p;
        i += stride;
    }

    return reduced_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_stride_gcd_update(long long *arr, int n, int stride, long long cap)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (cap < 0) {
        cap = -cap;
    }

    int i = 0;
    long long g = 0;
    while (i < n) {
        long long x = *(arr + i);
        if (x < 0) {
            x = -x;
        }
        if (x != 0) {
            if (g == 0) {
                g = x;
            } else {
                long long a = g;
                long long b = x;
                while (b != 0) {
                    long long r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }
        i += stride;
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(long long);
    long long reduced_sum = 0;
    int processed = 0;

    while (processed < count) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(count - processed));
        int64_t *base = (int64_t *)(void *)(arr + (ptrdiff_t)processed * (ptrdiff_t)stride);
        vint64m1_t vin = __riscv_vlse64_v_i64m1((const int64_t *)base, byte_stride, vl);

        vint64m1_t vout = vin;

        if (g > 1) {
            vint64m1_t vg = __riscv_vmv_v_x_i64m1((int64_t)g, vl);
            vint64m1_t vq = __riscv_vdiv_vv_i64m1(vin, vg, vl);
            vint64m1_t vqg = __riscv_vmul_vv_i64m1(vq, vg, vl);
            vint64m1_t vrem = __riscv_vsub_vv_i64m1(vin, vqg, vl);
            vbool64_t m_div = __riscv_vmseq_vx_i64m1_b64(vrem, 0, vl);

            vout = __riscv_vmerge_vvm_i64m1(vout, vq, m_div, vl);

            vbool64_t m_ndiv = __riscv_vmnot_m_b64(m_div, vl);
            vbool64_t m_gt = __riscv_vmsgt_vx_i64m1_b64(vin, (long long)cap, vl);
            vbool64_t m_lt = __riscv_vmslt_vx_i64m1_b64(vin, (long long)(-cap), vl);
            m_gt = __riscv_vmand_mm_b64(m_gt, m_ndiv, vl);
            m_lt = __riscv_vmand_mm_b64(m_lt, m_ndiv, vl);

            vint64m1_t vcap = __riscv_vmv_v_x_i64m1((int64_t)cap, vl);
            vint64m1_t vnegcap = __riscv_vmv_v_x_i64m1((int64_t)(-cap), vl);
            vout = __riscv_vmerge_vvm_i64m1(vout, vcap, m_gt, vl);
            vout = __riscv_vmerge_vvm_i64m1(vout, vnegcap, m_lt, vl);
        } else {
            vbool64_t m_gt = __riscv_vmsgt_vx_i64m1_b64(vin, (long long)cap, vl);
            vbool64_t m_lt = __riscv_vmslt_vx_i64m1_b64(vin, (long long)(-cap), vl);
            vint64m1_t vcap = __riscv_vmv_v_x_i64m1((int64_t)cap, vl);
            vint64m1_t vnegcap = __riscv_vmv_v_x_i64m1((int64_t)(-cap), vl);
            vout = __riscv_vmerge_vvm_i64m1(vout, vcap, m_gt, vl);
            vout = __riscv_vmerge_vvm_i64m1(vout, vnegcap, m_lt, vl);
        }

        __riscv_vsse64_v_i64m1(base, byte_stride, vout, vl);

        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vout, vzero1, vl);
        reduced_sum += (long long)__riscv_vmv_x_s_i64m1_i64(vred);

        processed += (int)vl;
    }

    return reduced_sum;
}
