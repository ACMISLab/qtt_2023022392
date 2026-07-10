/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4732
 * Dataset record id: teacher::codenet_b809de98e8b10bfc_variant_a::grounded_direct_v1
 * sample_id: codenet_b809de98e8b10bfc_variant_a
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
int reduce_strided_with_clamp(const int *arr, int n, int stride, int lower, int upper, int *count_clamped) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        if (count_clamped) {
            *count_clamped = 0;
        }
        return 0;
    }

    int sum = 0;
    int clamped = 0;
    for (int i = 0; i < n; ++i) {
        int v = arr[i * stride];
        if (v < lower) {
            sum += lower - v;
            clamped++;
        } else if (v > upper) {
            sum += v - upper;
            clamped++;
        } else {
            sum += v;
        }
    }

    if (count_clamped) {
        *count_clamped = clamped;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_with_clamp(const int *arr, int n, int stride, int lower, int upper, int *count_clamped)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        if (count_clamped) {
            *count_clamped = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t remaining = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    if (vlmax > remaining) {
        vlmax = remaining;
    }

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vclamp = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (remaining >= vlmax && vlmax != 0) {
        const size_t vl = vlmax;
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(arr + (ptrdiff_t)i * stride), byte_stride, vl);

        vbool32_t m_low = __riscv_vmslt_vx_i32m1_b32(v, lower, vl);
        vbool32_t m_high = __riscv_vmsgt_vx_i32m1_b32(v, upper, vl);

        vint32m1_t v_low = __riscv_vrsub_vx_i32m1(v, lower, vl);
        vint32m1_t v_high = __riscv_vsub_vx_i32m1(v, upper, vl);

        vint32m1_t vcontrib = v;
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, v_high, m_high, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, v_low, m_low, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);

        vbool32_t m_clamped = __riscv_vmor_mm_b32(m_low, m_high, vl);
        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_clamped, vl);
        vclamp = __riscv_vadd_vv_i32m1(vclamp, vinc, vl);

        i += (int)vl;
        remaining -= vl;
    }

    int sum = 0;
    int clamped = 0;
    if (vlmax != 0) {
        vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        __riscv_vse32_v_i32m1(&sum, vsum_red, 1);

        vint32m1_t vclamp_red = __riscv_vredsum_vs_i32m1_i32m1(vclamp, vzero, vlmax);
        __riscv_vse32_v_i32m1(&clamped, vclamp_red, 1);
    }

    while (remaining != 0) {
        int v = arr[i * stride];
        if (v < lower) {
            sum += lower - v;
            clamped += 1;
        } else if (v > upper) {
            sum += v - upper;
            clamped += 1;
        } else {
            sum += v;
        }
        i += 1;
        remaining -= 1;
    }

    if (count_clamped) {
        *count_clamped = clamped;
    }
    return sum;
}
