/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1279
 * Dataset record id: teacher::codenet_2d9a706abdc6568d_variant_a::grounded_direct_v1
 * sample_id: codenet_2d9a706abdc6568d_variant_a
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
int stride_peak_blend(int *array, int length, int stride, int pivot_index) {
    if (array == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (pivot_index < 0 || pivot_index >= length) {
        pivot_index = length / 2;
    }

    int peak = array[pivot_index];
    int peak_index = pivot_index;
    for (int i = 0; i < length; i += stride) {
        int v = array[i];
        if (v > peak) {
            peak = v;
            peak_index = i;
        }
    }

    int second_peak = -2147483647 - 1;
    for (int i = 0; i < length; i += stride) {
        if (i == peak_index) {
            continue;
        }
        if (array[i] > second_peak) {
            second_peak = array[i];
        }
    }
    if (second_peak == (-2147483647 - 1)) {
        second_peak = peak;
    }

    int sum = 0;
    for (int i = 0; i < length; ++i) {
        int v = array[i];
        if (i != peak_index && (i % stride) == 0) {
            if (v < second_peak) {
                v += (second_peak - v) / 2;
            } else if (v > peak) {
                v = peak;
            }
            array[i] = v;
        }
        sum += v;
    }

    return sum - (peak - second_peak);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_peak_blend(int *array, int length, int stride, int pivot_index)
{
    if (array == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (pivot_index < 0 || pivot_index >= length) {
        pivot_index = length / 2;
    }

    int peak = array[pivot_index];
    int peak_index = pivot_index;
    for (int i = 0; i < length; i += stride) {
        int v = array[i];
        if (v > peak) {
            peak = v;
            peak_index = i;
        }
    }

    int second_peak = (-2147483647 - 1);
    for (int i = 0; i < length; i += stride) {
        if (i == peak_index) {
            continue;
        }
        int v = array[i];
        if (v > second_peak) {
            second_peak = v;
        }
    }
    if (second_peak == (-2147483647 - 1)) {
        second_peak = peak;
    }

    const int count = (length - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int base = 0; base < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - base));
        int *p = array + (ptrdiff_t)base * (ptrdiff_t)stride;

        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)p, byte_stride, vl);

        const vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, second_peak, vl);
        const vint32m1_t vdiff = __riscv_vrsub_vx_i32m1(v, second_peak, vl);
        const vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdiff, 1, vl);
        const vint32m1_t vnew = __riscv_vadd_vv_i32m1(v, vhalf, vl);
        v = __riscv_vmerge_vvm_i32m1(v, vnew, m_lt, vl);

        __riscv_vsse32_v_i32m1((int32_t *)p, byte_stride, v, vl);
        base += (int)vl;
    }

    const size_t vlmax = __riscv_vsetvl_e32m4((size_t)length);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    vint32m4_t vsum_acc = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int i = 0; i < length; i += (int)vlmax) {
        const uint32_t remaining = (uint32_t)(length - i);
        const vbool8_t m_active = __riscv_vmsltu_vx_u32m4_b8(vid, remaining, vlmax);
        const vint32m4_t vx = __riscv_vle32_v_i32m4_m(m_active, (const int32_t *)(array + i), vlmax);
        vsum_acc = __riscv_vadd_vv_i32m4_m(m_active, vsum_acc, vx, vlmax);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vsum_red = __riscv_vredsum_vs_i32m4_i32m1(vsum_acc, vzero, vlmax);
    const int sum = __riscv_vmv_x_s_i32m1_i32(vsum_red);

    return sum - (peak - second_peak);
}
