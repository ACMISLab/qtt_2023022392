/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2336
 * Dataset record id: teacher::codenet_54dc23f0116b3e8d_simple_seed::grounded_direct_v1
 * sample_id: codenet_54dc23f0116b3e8d_simple_seed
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
int solve(const int *x, const int *y, int n, int c, int a, int b) {
    int maximum = 0;
    for (int idx = 0; idx < n; ++idx) {
        int i = x[idx];
        int j = y[idx];
        int pre = i * (100 + a) / 100 + j * (100 + a) / 100;
        int cur = i * (100 + b) / 100 + j * (100 + b) / 100;
        if (pre == c && cur > maximum) {
            maximum = cur;
        }
    }
    return maximum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *x, const int *y, int n, int c, int a, int b)
{
    const int kpre = 100 + a;
    const int kcur = 100 + b;

    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int idx = 0; idx < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

        vint32m1_t vx = __riscv_vle32_v_i32m1(x + idx, vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1(y + idx, vl);

        vint32m1_t vprex = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vx, kpre, vl), 100, vl);
        vint32m1_t vprey = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vy, kpre, vl), 100, vl);
        vint32m1_t vpre = __riscv_vadd_vv_i32m1(vprex, vprey, vl);

        vint32m1_t vcurx = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vx, kcur, vl), 100, vl);
        vint32m1_t vcury = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vy, kcur, vl), 100, vl);
        vint32m1_t vcur = __riscv_vadd_vv_i32m1(vcurx, vcury, vl);

        vbool32_t mpre = __riscv_vmseq_vx_i32m1_b32(vpre, c, vl);
        vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vcur, mpre, vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vcand, vl);

        idx += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred =
        __riscv_vredmax_vs_i32m1_i32m1(vmax, __riscv_vmv_v_x_i32m1(0, (size_t)1), vlmax);
    int maximum = 0;
    __riscv_vse32_v_i32m1(&maximum, vred, (size_t)1);
    return maximum;
}
