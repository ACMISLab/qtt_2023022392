/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2306
 * Dataset record id: teacher::codenet_53d3f14e9349bfac_variant_a::grounded_direct_v1
 * sample_id: codenet_53d3f14e9349bfac_variant_a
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
int count_and_sum_masked(const int *values, const unsigned char *mask, int begin, int end, int stride, int *selected_sum) {
    if (selected_sum) {
        *selected_sum = 0;
    }
    if (!values || !mask || !selected_sum || stride <= 0 || begin < 0 || end < begin) {
        return 0;
    }

    int count = 0;
    int sum = 0;
    for (int i = begin; i <= end; i += stride) {
        if (mask[i]) {
            int v = values[i];
            if (v >= 0) {
                sum += v;
            } else {
                sum += v / 2;
            }
            count++;
        }
    }

    *selected_sum = sum;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_and_sum_masked(const int *values, const unsigned char *mask, int begin, int end, int stride, int *selected_sum)
{
    if (selected_sum) {
        *selected_sum = 0;
    }
    if (!values || !mask || !selected_sum || stride <= 0 || begin < 0 || end < begin) {
        return 0;
    }

    long long diff = (long long)end - (long long)begin;
    int n = (int)(diff / (long long)stride) + 1;
    ptrdiff_t value_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t mask_byte_stride = (ptrdiff_t)stride;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t sum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t cnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int k = 0;
    while (k < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
        const int *vbase = values + (ptrdiff_t)begin + (ptrdiff_t)k * (ptrdiff_t)stride;
        const unsigned char *mbase = mask + (ptrdiff_t)begin + (ptrdiff_t)k * (ptrdiff_t)stride;

        vint32m1_t vv = __riscv_vlse32_v_i32m1(vbase, value_byte_stride, vl);
        vuint8mf4_t vm = __riscv_vlse8_v_u8mf4(mbase, mask_byte_stride, vl);
        vbool32_t msel = __riscv_vmsne_vx_u8mf4_b32(vm, 0, vl);

        cnt_acc = __riscv_vadd_vx_i32m1_m(msel, cnt_acc, 1, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
        vbool32_t mnotneg = __riscv_vmnot_m_b32(mneg, vl);
        vbool32_t mpossel = __riscv_vmand_mm_b32(msel, mnotneg, vl);
        vbool32_t mnegsel = __riscv_vmand_mm_b32(msel, mneg, vl);

        sum_acc = __riscv_vadd_vv_i32m1_m(mpossel, sum_acc, vv, vl);

        vint32m1_t vshift = __riscv_vsra_vx_i32m1(vv, 1, vl);
        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vv, 1, vl);
        vint32m1_t vdiv2 = __riscv_vadd_vv_i32m1(vshift, vand1, vl);
        sum_acc = __riscv_vadd_vv_i32m1_m(mnegsel, sum_acc, vdiv2, vl);

        k += (int)vl;
    }

    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t sum_red = __riscv_vredsum_vs_i32m1_i32m1(sum_acc, z, vlmax);
    vint32m1_t cnt_red = __riscv_vredsum_vs_i32m1_i32m1(cnt_acc, z, vlmax);

    int sum = __riscv_vmv_x_s_i32m1_i32(sum_red);
    int count = __riscv_vmv_x_s_i32m1_i32(cnt_red);
    *selected_sum = sum;
    return count;
}
