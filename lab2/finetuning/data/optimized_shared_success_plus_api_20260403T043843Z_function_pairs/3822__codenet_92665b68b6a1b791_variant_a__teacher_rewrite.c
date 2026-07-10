/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3822
 * Dataset record id: teacher::codenet_92665b68b6a1b791_variant_a::grounded_direct_v1
 * sample_id: codenet_92665b68b6a1b791_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_retry_fission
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
int reduce_strided_conditional(int *arr, int n, int stride, int threshold, int delta)
{
    int i = 0;
    int sum = 0;
    if (stride <= 0)
    {
        return 0;
    }
    while (i < n)
    {
        int idx = i * stride;
        if (idx >= n)
        {
            break;
        }
        if (arr[idx] < threshold)
        {
            arr[idx] = arr[idx] + delta;
        }
        sum += arr[idx];
        i++;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_conditional(int *arr, int n, int stride, int threshold, int delta)
{
    if (stride <= 0 || n <= 0) {
        return 0;
    }

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    if ((size_t)count <= vlmax) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)arr, byte_stride, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vs, threshold, vl);
        vs = __riscv_vadd_vx_i32m1_m(m_lt, vs, delta, vl);
        __riscv_vsse32_v_i32m1((int32_t *)arr, byte_stride, vs, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vs, vzero, vl);
        return __riscv_vmv_x_s_i32m1_i32(vsum);
    }

    int sum = 0;
    int i = 0;
    int chunk = (int)vlmax;
    int full = (count / chunk) * chunk;
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (; i < full; i += chunk) {
        int32_t *base = (int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride);
        size_t vl = vlmax;
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vs, threshold, vl);
        vs = __riscv_vadd_vx_i32m1_m(m_lt, vs, delta, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, vs, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
    }

    {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        sum = __riscv_vmv_x_s_i32m1_i32(vsum);
    }

    for (; i < count; ++i) {
        int idx = i * stride;
        int v = arr[idx];
        if (v < threshold) {
            v += delta;
            arr[idx] = v;
        }
        sum += v;
    }

    return sum;
}
