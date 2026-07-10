/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3311
 * Dataset record id: teacher::codenet_7dbe88191c48794e_variant_a::grounded_direct_v1
 * sample_id: codenet_7dbe88191c48794e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long smooth_stride_monotone(int *values, int size, int stride, int tolerance)
{
    if (!values || size <= 0 || stride <= 0)
        return 0;

    int pos = stride;
    while (pos < size)
    {
        int prev = pos - stride;
        int left = values[prev];
        int right = values[pos];

        if (right + tolerance >= left)
        {
            pos += stride;
        }
        else
        {
            int gap = left - right - tolerance;
            int move = gap / 2;
            values[prev] = left - move;
            values[pos] = right + (gap - move);

            if (prev >= stride)
                pos -= stride;
            else
                pos = stride;
        }
    }

    long long sum = 0;
    int idx = 0;
    while (idx < size)
    {
        sum += values[idx];
        idx += stride;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long smooth_stride_monotone(int *values, int size, int stride, int tolerance)
{
    if (!values || size <= 0 || stride <= 0)
        return 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int pos = stride;

    while (pos < size)
    {
        size_t remaining = ((size_t)(size - pos) + (size_t)stride - 1) / (size_t)stride;
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t vleft = __riscv_vlse32_v_i32m1(values + (pos - stride), byte_stride, vl);
        vint32m1_t vright = __riscv_vlse32_v_i32m1(values + pos, byte_stride, vl);
        vint32m1_t vright_tol = __riscv_vadd_vx_i32m1(vright, tolerance, vl);

        vbool32_t m_fail = __riscv_vmslt_vv_i32m1_b32(vright_tol, vleft, vl);
        long fail_lane = __riscv_vfirst_m_b32(m_fail, vl);
        if (fail_lane < 0)
        {
            pos += (int)vl * stride;
            continue;
        }

        pos += (int)fail_lane * stride;

        int prev = pos - stride;
        int left = values[prev];
        int right = values[pos];
        int gap = left - right - tolerance;
        int move = gap / 2;
        values[prev] = left - move;
        values[pos] = right + (gap - move);

        if (prev >= stride)
            pos -= stride;
        else
            pos = stride;
    }

    size_t count = ((size_t)size + (size_t)stride - 1) / (size_t)stride;
    size_t vlmax = __riscv_vsetvl_e32m1(count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (size_t i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1(count - i);
        const int *ptr = values + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(ptr, byte_stride, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vwadd_vx_i64m2(v, 0, vl), vl);
        i += vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    return (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax));
}
