/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1749
 * Dataset record id: teacher::codenet_3eb45323cfb79ea1_simple_seed::grounded_direct_v1
 * sample_id: codenet_3eb45323cfb79ea1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int solve(const int *x, const int *y, int n, int a, int b, int c) {
    int maximum = 0;
    for (int i = 0; i < n; ++i) {
        int pre = x[i] * (100 + a) / 100 + y[i] * (100 + a) / 100;
        int cur = x[i] * (100 + b) / 100 + y[i] * (100 + b) / 100;
        int better = (pre == c) && (cur > maximum);
        maximum = better ? cur : maximum;
    }
    return maximum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *x, const int *y, int n, int a, int b, int c)
{
    const int32_t *x32 = (const int32_t *)x;
    const int32_t *y32 = (const int32_t *)y;
    const int32_t pa = (int32_t)(100 + a);
    const int32_t pb = (int32_t)(100 + b);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1(x32 + i, vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1(y32 + i, vl);

        vint32m1_t vprex = __riscv_vmul_vx_i32m1(vx, pa, vl);
        vint32m1_t vprey = __riscv_vmul_vx_i32m1(vy, pa, vl);
        vint32m1_t vcurx = __riscv_vmul_vx_i32m1(vx, pb, vl);
        vint32m1_t vcury = __riscv_vmul_vx_i32m1(vy, pb, vl);

        vprex = __riscv_vdiv_vx_i32m1(vprex, 100, vl);
        vprey = __riscv_vdiv_vx_i32m1(vprey, 100, vl);
        vcurx = __riscv_vdiv_vx_i32m1(vcurx, 100, vl);
        vcury = __riscv_vdiv_vx_i32m1(vcury, 100, vl);

        vint32m1_t vpre = __riscv_vadd_vv_i32m1(vprex, vprey, vl);
        vint32m1_t vcur = __riscv_vadd_vv_i32m1(vcurx, vcury, vl);

        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vpre, (int32_t)c, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcur_sel = __riscv_vmerge_vvm_i32m1(vzero, vcur, m, vl);
        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vcur_sel, vl);

        i += (int)vl;
    }

    vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vzero_max, vlmax);
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vred, vl1);
    return (int)out[0];
}
