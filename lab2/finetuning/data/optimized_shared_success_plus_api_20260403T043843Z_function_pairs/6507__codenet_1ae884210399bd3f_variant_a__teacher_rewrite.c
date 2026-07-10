/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6507
 * Dataset record id: teacher::codenet_1ae884210399bd3f_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1ae884210399bd3f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int stride_conditional_reduce(int *arr, int n, int start, int step, int limit) {
    int idx = start;
    int acc = 0;
    if (arr == 0 || n <= 0 || step <= 0 || start < 0) {
        return 0;
    }
    while (idx < n) {
        int v = arr[idx];
        if ((idx & 1) == 0) {
            v -= limit;
        } else {
            v += limit;
        }
        if (v < 0) {
            arr[idx] = 0;
        } else if (v > 1000000) {
            arr[idx] = 1000000;
        } else {
            arr[idx] = v;
        }
        acc += *(arr + idx);
        idx += step;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reduce(int *arr, int n, int start, int step, int limit)
{
    int idx = start;
    unsigned int acc = 0u;
    if (arr == 0 || n <= 0 || step <= 0 || start < 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);
    const int step_is_odd = step & 1;

    while (idx < n) {
        size_t remaining = (size_t)((n - idx + step - 1) / step);
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t v = __riscv_vlse32_v_i32m1(arr + idx, byte_stride, vl);

        if (!step_is_odd) {
            if ((idx & 1) == 0) {
                v = __riscv_vsub_vx_i32m1(v, limit, vl);
            } else {
                v = __riscv_vadd_vx_i32m1(v, limit, vl);
            }
        } else {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t lane1 = __riscv_vand_vx_u32m1(vid, 1u, vl);
            vbool32_t even_mask = ((idx & 1) == 0) ? __riscv_vmseq_vx_u32m1_b32(lane1, 0u, vl)
                                                   : __riscv_vmseq_vx_u32m1_b32(lane1, 1u, vl);
            v = __riscv_vsub_vx_i32m1_m(even_mask, v, limit, vl);
            vbool32_t odd_mask = __riscv_vmnot_m_b32(even_mask, vl);
            v = __riscv_vadd_vx_i32m1_m(odd_mask, v, limit, vl);
        }

        v = __riscv_vmax_vx_i32m1(v, 0, vl);
        v = __riscv_vmin_vx_i32m1(v, 1000000, vl);

        __riscv_vsse32_v_i32m1(arr + idx, byte_stride, v, vl);

        vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vreinterpret_v_i32m1_u32m1(v), vl);

        idx += (int)vl * step;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    acc = __riscv_vmv_x_s_u32m1_u32(vsum);
    return (int)acc;
}
