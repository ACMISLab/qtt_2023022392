/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6035
 * Dataset record id: teacher::codenet_391983d738e30767_variant_a::whitelist_strict_v1
 * sample_id: codenet_391983d738e30767_variant_a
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
int calc(const int *arr, int n, int stride, int threshold){
    int i = 0;
    int acc = 0;
    if (stride <= 0) {
        return 0;
    }
    while (i < n) {
        int v = arr[i];
        if (v > threshold) {
            acc += v;
        } else if ((*(arr + i) & 1) != 0) {
            acc += 1;
        }
        i += stride;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(const int *arr, int n, int stride, int threshold)
{
    if (stride <= 0 || n <= 0) {
        return 0;
    }

    int count = (n - 1) / stride + 1;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const int32_t *base = (const int32_t *)arr;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    int vec_count = (int)(count / (int)vlmax) * (int)vlmax;

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int idx = 0;
    while (idx < vec_count) {
        size_t vl = __riscv_vsetvl_e32m1(vlmax);
        const int32_t *p = base + (ptrdiff_t)idx * (ptrdiff_t)stride;

        vint32m1_t vs = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
        vbool32_t le = __riscv_vmsle_vx_i32m1_b32(vs, (int32_t)threshold, vl);
        vint32m1_t gt_v = __riscv_vmerge_vxm_i32m1(vs, 0, le, vl);

        vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vs, (int32_t)threshold, vl);
        vint32m1_t vodd = __riscv_vand_vx_i32m1(vs, 1, vl);
        vint32m1_t le_odd = __riscv_vmerge_vxm_i32m1(vodd, 0, gt, vl);

        vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(gt_v, le_odd, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
        idx += (int)vl;
    }

    size_t vlr = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlr);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlr);

    int32_t acc_vec = 0;
    {
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        __riscv_vse32_v_i32m1(&acc_vec, vred, vl1);
    }

    int acc = (int)acc_vec;
    for (int k = vec_count; k < count; ++k) {
        int v = arr[k * stride];
        if (v > threshold) {
            acc += v;
        } else if ((v & 1) != 0) {
            acc += 1;
        }
    }
    return acc;
}
