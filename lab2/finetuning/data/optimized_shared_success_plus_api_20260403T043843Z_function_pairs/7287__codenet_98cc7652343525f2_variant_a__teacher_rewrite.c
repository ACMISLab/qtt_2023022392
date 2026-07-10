/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7287
 * Dataset record id: teacher::codenet_98cc7652343525f2_variant_a::grounded_direct_v1
 * sample_id: codenet_98cc7652343525f2_variant_a
 * split: test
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
int count_positive_stride(const int *arr, int n, int stride)
{
    int count = 0;
    int i = 0;
    if (stride <= 0)
    {
        return 0;
    }
    while (i < n)
    {
        if (*(arr + i) > 0)
        {
            count += 1;
        }
        i += stride;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_positive_stride(const int *arr, int n, int stride)
{
    if (stride <= 0 || n <= 0) {
        return 0;
    }

    int total = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    int vlmax_i = (int)vlmax;
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);

    int k = 0;
    for (; k + vlmax_i <= total; k += vlmax_i) {
        size_t vl = vlmax;
        vint32m1_t v = __riscv_vlse32_v_i32m1(
            (const int32_t *)(arr + (ptrdiff_t)k * (ptrdiff_t)stride), byte_stride, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero_max, 1, mpos, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);
    }

    int tail = 0;
    for (; k < total; ++k) {
        tail += (arr[(ptrdiff_t)k * (ptrdiff_t)stride] > 0);
    }

    size_t vl = vlmax;
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int vec_sum = __riscv_vmv_x_s_i32m1_i32(vsum);
    return vec_sum + tail;
}
