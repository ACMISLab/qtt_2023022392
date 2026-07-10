/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6467
 * Dataset record id: teacher::codenet_16097f3595c6b59f_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_16097f3595c6b59f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long reduce_strided_delta_xor(const int *arr, int n, int stride, int pivot)
{
    long long delta_sum = 0;
    unsigned int mix = 0u;

    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];

        if (v > pivot) {
            delta_sum += (long long)(v - pivot);
        } else {
            delta_sum -= (long long)(pivot - v);
        }

        if ((v & 1) == 0) {
            mix ^= ((unsigned int)v + (unsigned int)i);
        } else {
            mix ^= ((unsigned int)v * 3u + (unsigned int)(i + 1));
        }
    }

    return delta_sum + (long long)mix;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_delta_xor(const int *arr, int n, int stride, int pivot)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int count = (n - 1) / stride + 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    vuint32m1_t vmix = __riscv_vmv_v_x_u32m1(0u, vlmax);

    for (int i = 0; i < n; ) {
        int remaining = n - i;
        int lanes_left = (remaining - 1) / stride + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)lanes_left);

        vint32m1_t v = __riscv_vlse32_v_i32m1(arr + i, byte_stride, vl);
        vint64m2_t vdiff64 = __riscv_vwsub_vx_i64m2(v, pivot, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vdiff64, vl);

        vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(voff, (uint32_t)i, vl);

        vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vu, 1u, vl);
        vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vlsb, 0u, vl);

        vuint32m1_t even_expr = __riscv_vadd_vv_u32m1(vu, vidx, vl);
        vuint32m1_t odd_mul = __riscv_vmul_vx_u32m1(vu, 3u, vl);
        vuint32m1_t idx1 = __riscv_vadd_vx_u32m1(vidx, 1u, vl);
        vuint32m1_t odd_expr = __riscv_vadd_vv_u32m1(odd_mul, idx1, vl);

        vuint32m1_t expr = __riscv_vmerge_vvm_u32m1(odd_expr, even_expr, meven, vl);
        vmix = __riscv_vxor_vv_u32m1(vmix, expr, vl);

        i += (int)vl * stride;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred64 = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
    int64_t delta_sum = 0;
    __riscv_vse64_v_i64m1(&delta_sum, vred64, 1);

    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vred32 = __riscv_vredxor_vs_u32m1_u32m1(vmix, vzero32, vlmax);
    uint32_t mix = 0;
    __riscv_vse32_v_u32m1(&mix, vred32, 1);

    return (long long)delta_sum + (long long)mix;
}
