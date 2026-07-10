/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1669
 * Dataset record id: teacher::codenet_3b87692745f1abaa_simple_seed::grounded_direct_v1
 * sample_id: codenet_3b87692745f1abaa_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int update_rows(int n, int (*restrict b)[5], const int *restrict c_values) {
    int ret = 0;
    for (int j = 0; j < n; ++j) {
        int c = c_values[j];
        if (c >= 3) {
            ret += b[j][4] * c;
            for (int l = 4; l > 4 - c; --l) {
                b[j][l] = -1;
            }
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_rows(int n, int (*restrict b)[5], const int *restrict c_values)
{
    const ptrdiff_t row_stride_bytes = (ptrdiff_t)5 * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

        vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(c_values + j), vl);
        vbool32_t m3 = __riscv_vmsge_vx_i32m1_b32(vc, 3, vl);

        vint32m1_t vb4 =
            __riscv_vlse32_v_i32m1((const int32_t *)&b[j][4], row_stride_bytes, vl);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vb4, vc, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vprod = __riscv_vmerge_vvm_i32m1(vzero, vprod, m3, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);

        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vsse32_v_i32m1_m(m3, (int32_t *)&b[j][4], row_stride_bytes, vneg1, vl);
        __riscv_vsse32_v_i32m1_m(m3, (int32_t *)&b[j][3], row_stride_bytes, vneg1, vl);
        __riscv_vsse32_v_i32m1_m(m3, (int32_t *)&b[j][2], row_stride_bytes, vneg1, vl);

        vbool32_t m4 = __riscv_vmsge_vx_i32m1_b32(vc, 4, vl);
        __riscv_vsse32_v_i32m1_m(m4, (int32_t *)&b[j][1], row_stride_bytes, vneg1, vl);

        vbool32_t m5 = __riscv_vmsge_vx_i32m1_b32(vc, 5, vl);
        __riscv_vsse32_v_i32m1_m(m5, (int32_t *)&b[j][0], row_stride_bytes, vneg1, vl);

        j += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t ret;
    __riscv_vse32_v_i32m1(&ret, vred, (size_t)1);
    return (int)ret;
}
