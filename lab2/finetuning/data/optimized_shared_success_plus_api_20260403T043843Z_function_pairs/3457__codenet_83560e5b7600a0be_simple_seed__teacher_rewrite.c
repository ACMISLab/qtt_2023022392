/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3457
 * Dataset record id: teacher::codenet_83560e5b7600a0be_simple_seed::grounded_direct_v1
 * sample_id: codenet_83560e5b7600a0be_simple_seed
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
int solve(const int *a, const int *b, int n, int s, int x, int y) {
    int res = 0;
    for (int i = 0; i < n; ++i) {
        int lhs = a[i] * (100 + x) / 100 + b[i] * (100 + x) / 100;
        int cand = a[i] * (100 + y) / 100 + b[i] * (100 + y) / 100;
        if (lhs == s && cand > res) {
            res = cand;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *a, const int *b, int n, int s, int x, int y)
{
    const int kx = 100 + x;
    const int ky = 100 + y;

    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t va = __riscv_vle32_v_i32m1(a + i, vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1(b + i, vl);

        vint32m1_t vax = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(va, kx, vl), 100, vl);
        vint32m1_t vbx = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vb, kx, vl), 100, vl);
        vint32m1_t vlhs = __riscv_vadd_vv_i32m1(vax, vbx, vl);

        vint32m1_t vay = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(va, ky, vl), 100, vl);
        vint32m1_t vby = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vb, ky, vl), 100, vl);
        vint32m1_t vcand = __riscv_vadd_vv_i32m1(vay, vby, vl);

        vbool32_t mlhs = __riscv_vmseq_vx_i32m1_b32(vlhs, s, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vcand, mlhs, vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vsel, vl);

        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred =
        __riscv_vredmax_vs_i32m1_i32m1(vmax, __riscv_vmv_v_x_i32m1(0, (size_t)1), vlmax);
    int maximum = 0;
    __riscv_vse32_v_i32m1(&maximum, vred, (size_t)1);
    return maximum;
}
