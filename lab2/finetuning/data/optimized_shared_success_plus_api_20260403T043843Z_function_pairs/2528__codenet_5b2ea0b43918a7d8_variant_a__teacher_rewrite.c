/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2528
 * Dataset record id: teacher::codenet_5b2ea0b43918a7d8_variant_a::grounded_direct_v1
 * sample_id: codenet_5b2ea0b43918a7d8_variant_a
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
int remap_stride_reduce(const int *src, int n, int stride, int pivot, int match_value, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int sum = 0;
    int k = 0;
    for (int i = 0; i < n; i += stride) {
        int x = src[i];
        int y;
        if (x == pivot) {
            y = match_value;
        } else if (x < pivot) {
            y = x + (pivot - x) / 2;
        } else {
            y = x - (x - pivot) / 2;
        }
        dst[k++] = y;
        sum += y;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int remap_stride_reduce(const int *src, int n, int stride, int pivot, int match_value, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (n - 1) / stride + 1;
    long byte_stride = (long)stride * (long)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int t = 0; t < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
        const int *base = src + (size_t)t * (size_t)stride;
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vx, pivot, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vx, pivot, vl);

        vint32m1_t vp = __riscv_vmv_v_x_i32m1(pivot, vl);
        vint32m1_t diff_lt = __riscv_vsub_vv_i32m1(vp, vx, vl);
        vint32m1_t half_lt = __riscv_vsra_vx_i32m1(diff_lt, 1, vl);
        vint32m1_t y_lt = __riscv_vadd_vv_i32m1(vx, half_lt, vl);

        vint32m1_t diff_gt = __riscv_vsub_vv_i32m1(vx, vp, vl);
        vint32m1_t half_gt = __riscv_vsra_vx_i32m1(diff_gt, 1, vl);
        vint32m1_t y_gt = __riscv_vsub_vv_i32m1(vx, half_gt, vl);

        vint32m1_t vy = __riscv_vmerge_vvm_i32m1(y_gt, y_lt, m_lt, vl);
        vy = __riscv_vmerge_vxm_i32m1(vy, match_value, m_eq, vl);

        __riscv_vse32_v_i32m1(dst + t, vy, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vy, vl);
        t += (int)vl;
    }

    vint32m1_t vsum =
        __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vsum);
}
