/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6623
 * Dataset record id: teacher::codenet_0462bc40b19b4243_variant_a::grounded_direct_v1
 * sample_id: codenet_0462bc40b19b4243_variant_a
 * split: val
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
int reduce_stride_unique(const int *arr, int len, int stride, int *out_sum) {
    if (arr == 0 || out_sum == 0 || len <= 0 || stride <= 0) {
        return -1;
    }

    int sum = 0;
    int repeat_count = 0;

    for (int i = 0; i < len; i += stride) {
        int v = *(arr + i);
        int seen_before = 0;

        for (int j = i - stride; j >= 0; j -= stride) {
            if (*(arr + j) == v) {
                seen_before = 1;
                break;
            }
        }

        if (seen_before) {
            sum -= v;
            repeat_count += 1;
        } else {
            sum += v;
        }
    }

    *out_sum = sum;
    return repeat_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_unique(const int *arr, int len, int stride, int *out_sum)
{
    if (arr == 0 || out_sum == 0 || len <= 0 || stride <= 0) {
        return -1;
    }

    int count = 1 + (len - 1) / stride;

    int sum = 0;
    int repeat_count = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int idx = 0; idx < count; ++idx) {
        int v = arr[(ptrdiff_t)idx * (ptrdiff_t)stride];
        int seen_before = 0;

        int j = 0;
        while (j < idx) {
            size_t rem = (size_t)(idx - j);
            size_t vl = rem > vlmax ? vlmax : rem;
            const int32_t *basep = (const int32_t *)(arr + (ptrdiff_t)j * (ptrdiff_t)stride);
            vint32m1_t vprev = __riscv_vlse32_v_i32m1(basep, byte_stride, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vprev, v, vl);
            if (__riscv_vfirst_m_b32(meq, vl) >= 0) {
                seen_before = 1;
                break;
            }
            j += (int)vl;
        }

        if (seen_before) {
            sum -= v;
            repeat_count += 1;
        } else {
            sum += v;
        }
    }

    *out_sum = sum;
    return repeat_count;
}
