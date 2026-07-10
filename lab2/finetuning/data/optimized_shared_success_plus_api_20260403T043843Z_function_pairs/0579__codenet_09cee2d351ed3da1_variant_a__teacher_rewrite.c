/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0579
 * Dataset record id: teacher::codenet_09cee2d351ed3da1_variant_a::skeleton_first_v1
 * sample_id: codenet_09cee2d351ed3da1_variant_a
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
int reduce_strided_if_increasing(const int *arr, int n, int stride, int pivot, int *sum_out) {
    if (arr == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int acc = 0;
    int strictly_increasing = 1;

    for (int i = 0; i < n; i += stride) {
        int v = *(arr + i);

        if (i >= stride && v <= *(arr + i - stride)) {
            strictly_increasing = 0;
        }

        if (v > pivot) {
            acc += v - pivot;
        } else {
            acc += v;
        }
    }

    *sum_out = acc;
    return strictly_increasing;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_if_increasing(const int *arr, int n, int stride, int pivot, int *sum_out)
{
    if (arr == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int strictly_increasing = 1;
    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int acc = 0;
    int prev = 0;
    int has_prev = 0;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int j = 0;
    for (; j + (int)vlmax <= count; j += (int)vlmax) {
        size_t vl = vlmax;
        const int *base = arr + (ptrdiff_t)j * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        if (strictly_increasing) {
            vint32m1_t vprev;
            vbool32_t vbad;
            if (has_prev) {
                vprev = __riscv_vslide1up_vx_i32m1(vs, prev, vl);
                vbad = __riscv_vmnot_m_b32(__riscv_vmsgt_vv_i32m1_b32(vs, vprev, vl), vl);
            } else {
                vprev = __riscv_vslide1up_vx_i32m1(vs, 0, vl);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vbool32_t vgt0 = __riscv_vmsne_vx_u32m1_b32(vid, 0, vl);
                vbool32_t vok = __riscv_vmsgt_vv_i32m1_b32(vs, vprev, vl);
                vbad = __riscv_vmand_mm_b32(vgt0, __riscv_vmnot_m_b32(vok, vl), vl);
            }
            if (__riscv_vfirst_m_b32(vbad, vl) >= 0) {
                strictly_increasing = 0;
            }
        }

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vs, (size_t)(vl - 1), vl);
        prev = __riscv_vmv_x_s_i32m1_i32(vlast);
        has_prev = 1;

        vbool32_t mp = __riscv_vmsgt_vx_i32m1_b32(vs, pivot, vl);
        vint32m1_t vsub = __riscv_vsub_vx_i32m1(vs, pivot, vl);
        vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vs, vsub, mp, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vadj, vl);
    }

    if (j > 0) {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        acc = __riscv_vmv_x_s_i32m1_i32(vsum);
    }

    if (j < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
        const int *base = arr + (ptrdiff_t)j * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        if (strictly_increasing) {
            vint32m1_t vprev;
            vbool32_t vbad;
            if (has_prev) {
                vprev = __riscv_vslide1up_vx_i32m1(vs, prev, vl);
                vbad = __riscv_vmnot_m_b32(__riscv_vmsgt_vv_i32m1_b32(vs, vprev, vl), vl);
            } else {
                vprev = __riscv_vslide1up_vx_i32m1(vs, 0, vl);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vbool32_t vgt0 = __riscv_vmsne_vx_u32m1_b32(vid, 0, vl);
                vbool32_t vok = __riscv_vmsgt_vv_i32m1_b32(vs, vprev, vl);
                vbad = __riscv_vmand_mm_b32(vgt0, __riscv_vmnot_m_b32(vok, vl), vl);
            }
            if (__riscv_vfirst_m_b32(vbad, vl) >= 0) {
                strictly_increasing = 0;
            }
        }

        vbool32_t mp = __riscv_vmsgt_vx_i32m1_b32(vs, pivot, vl);
        vint32m1_t vsub = __riscv_vsub_vx_i32m1(vs, pivot, vl);
        vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vs, vsub, mp, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vadj, vzero, vl);
        acc += __riscv_vmv_x_s_i32m1_i32(vsum);
    }

    *sum_out = acc;
    return strictly_increasing;
}
