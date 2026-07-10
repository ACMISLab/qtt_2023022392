/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2525
 * Dataset record id: teacher::codenet_5b0ddad635eb8f14_simple_seed::grounded_direct_v1
 * sample_id: codenet_5b0ddad635eb8f14_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int frommcxi(const char *x, int n) {
    int res = 0;
    int mul = 1;
    for (int i = 0; i < n; ++i) {
        char c = x[i];
        if (c == 'm') {
            res += mul * 1000;
            mul = 1;
        } else if (c == 'c') {
            res += mul * 100;
            mul = 1;
        } else if (c == 'x') {
            res += mul * 10;
            mul = 1;
        } else if (c == 'i') {
            res += mul;
            mul = 1;
        } else {
            mul = c - '0';
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int frommcxi(const char *x, int n)
{
    if (n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e8m1();
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);
    int8_t prev_c = 'm';

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vint8m1_t vcur = __riscv_vle8_v_i8m1((const int8_t *)(x + i), vl);
        vint8m1_t vprev = __riscv_vslide1up_vx_i8m1(vcur, prev_c, vl);

        vbool8_t prev_is_m = __riscv_vmseq_vx_i8m1_b8(vprev, (int8_t)'m', vl);
        vbool8_t prev_is_c = __riscv_vmseq_vx_i8m1_b8(vprev, (int8_t)'c', vl);
        vbool8_t prev_is_x = __riscv_vmseq_vx_i8m1_b8(vprev, (int8_t)'x', vl);
        vbool8_t prev_is_i = __riscv_vmseq_vx_i8m1_b8(vprev, (int8_t)'i', vl);
        vbool8_t prev_is_unit = __riscv_vmor_mm_b8(__riscv_vmor_mm_b8(prev_is_m, prev_is_c, vl),
                                                   __riscv_vmor_mm_b8(prev_is_x, prev_is_i, vl),
                                                   vl);

        vbool8_t cur_is_m = __riscv_vmseq_vx_i8m1_b8(vcur, (int8_t)'m', vl);
        vbool8_t cur_is_c = __riscv_vmseq_vx_i8m1_b8(vcur, (int8_t)'c', vl);
        vbool8_t cur_is_x = __riscv_vmseq_vx_i8m1_b8(vcur, (int8_t)'x', vl);
        vbool8_t cur_is_i = __riscv_vmseq_vx_i8m1_b8(vcur, (int8_t)'i', vl);

        vint32m4_t vval = __riscv_vmv_v_x_i32m4(0, vl);
        vval = __riscv_vmerge_vxm_i32m4(vval, 1, cur_is_i, vl);
        vval = __riscv_vmerge_vxm_i32m4(vval, 10, cur_is_x, vl);
        vval = __riscv_vmerge_vxm_i32m4(vval, 100, cur_is_c, vl);
        vval = __riscv_vmerge_vxm_i32m4(vval, 1000, cur_is_m, vl);

        vint32m4_t vmul = __riscv_vsub_vx_i32m4(__riscv_vsext_vf4_i32m4(vprev, vl), (int32_t)'0', vl);
        vmul = __riscv_vmerge_vxm_i32m4(vmul, 1, prev_is_unit, vl);

        vacc = __riscv_vadd_vv_i32m4(vacc, __riscv_vmul_vv_i32m4(vmul, vval, vl), vl);

        prev_c = (int8_t)x[i + (int)vl - 1];
        i += (int)vl;
    }

    vint32m1_t vres =
        __riscv_vredsum_vs_i32m4_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vres);
}
