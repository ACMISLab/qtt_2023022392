/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5538
 * Dataset record id: teacher::codenet_dc6b8ecb7a2eba54_variant_a::grounded_direct_v1
 * sample_id: codenet_dc6b8ecb7a2eba54_variant_a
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
int accumulate_strided_cost(const int *data, int n, int stride, int pivot, int *below_pivot_count) {
    int total = 0;
    int below = 0;
    if (data == 0 || n <= 0 || stride <= 0) {
        if (below_pivot_count) {
            *below_pivot_count = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; i += stride) {
        int v = *(data + i);
        if (v >= pivot) {
            int diff = v - pivot;
            total += diff * diff * stride;
        } else {
            total += (pivot - v) * stride;
            below++;
        }
    }

    if (below_pivot_count) {
        *below_pivot_count = below;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_cost(const int *data, int n, int stride, int pivot, int *below_pivot_count)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        if (below_pivot_count) {
            *below_pivot_count = 0;
        }
        return 0;
    }

    int count = ((n - 1) / stride) + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc_inner = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc_below = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    int32_t inner_scalar = 0;
    int32_t below_scalar = 0;

    int k = 0;
    for (; k + (int)vlmax <= count; k += (int)vlmax) {
        const int *ptr = data + (long)k * (long)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)ptr, byte_stride, vlmax);

        vbool32_t mbelow = __riscv_vmslt_vx_i32m1_b32(v, pivot, vlmax);
        vbool32_t mge = __riscv_vmnot_m_b32(mbelow, vlmax);

        vint32m1_t diff = __riscv_vsub_vx_i32m1(v, pivot, vlmax);
        vint32m1_t sq = __riscv_vmul_vv_i32m1(diff, diff, vlmax);
        vint32m1_t lin = __riscv_vmul_vx_i32m1(diff, -1, vlmax);

        vacc_inner = __riscv_vadd_vv_i32m1_m(mge, vacc_inner, sq, vlmax);
        vacc_inner = __riscv_vadd_vv_i32m1_m(mbelow, vacc_inner, lin, vlmax);
        vacc_below = __riscv_vadd_vv_i32m1_m(mbelow, vacc_below, vone, vlmax);
    }

    for (; k < count; ++k) {
        int v = *(data + (long)k * (long)stride);
        if (v >= pivot) {
            int diff = v - pivot;
            inner_scalar += diff * diff;
        } else {
            inner_scalar += (pivot - v);
            below_scalar += 1;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred_inner = __riscv_vredsum_vs_i32m1_i32m1(vacc_inner, vzero, vlmax);
    vint32m1_t vred_below = __riscv_vredsum_vs_i32m1_i32m1(vacc_below, vzero, vlmax);

    int32_t inner_sum = 0;
    int32_t below = 0;
    __riscv_vse32_v_i32m1(&inner_sum, vred_inner, 1);
    __riscv_vse32_v_i32m1(&below, vred_below, 1);

    if (below_pivot_count) {
        *below_pivot_count = (int)(below + below_scalar);
    }

    long long total64 = (long long)(inner_sum + inner_scalar) * (long long)stride;
    return (int)total64;
}
