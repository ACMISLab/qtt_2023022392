/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5673
 * Dataset record id: teacher::codenet_e6d03f10e7001603_variant_a::grounded_direct_v1
 * sample_id: codenet_e6d03f10e7001603_variant_a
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
long long strided_conditional_reduce(const int *arr, int n, int stride, int pivot) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long acc = 0;
    for (int i = 0; i < n; ++i) {
        int v = arr[i * stride];
        if (v >= pivot) {
            acc += (long long)(v - pivot) * (n - i);
        } else {
            acc -= (long long)(pivot - v) * (i + 1);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_conditional_reduce(const int *arr, int n, int stride, int pivot)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *base = (const int32_t *)arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(v, (int32_t)pivot, vl);
        vint32m1_t diff = __riscv_vsub_vx_i32m1(v, (int32_t)pivot, vl);

        vuint32m1_t lane = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx_u = __riscv_vadd_vx_u32m1(lane, (uint32_t)i, vl);
        vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(idx_u);

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t w_ge = __riscv_vsub_vv_i32m1(vn, idx, vl);
        vint32m1_t w_lt = __riscv_vadd_vx_i32m1(idx, 1, vl);
        vint32m1_t w = __riscv_vmerge_vvm_i32m1(w_lt, w_ge, ge, vl);

        vacc = __riscv_vwmacc_vv_i64m2(vacc, diff, w, vl);
        i += (int)vl;
    }

    size_t vlr = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, zero, vlr);

    int64_t out = 0;
    __riscv_vse64_v_i64m1(&out, red, 1);
    return (long long)out;
}
