/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3858
 * Dataset record id: teacher::codenet_93aa3d0b1f0dd791_simple_seed::grounded_direct_v1
 * sample_id: codenet_93aa3d0b1f0dd791_simple_seed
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
int accumulate_path_cost_simple(const int *sx, const int *sy, const int *gx, const int *gy, int n) {
    int i = 0;
    int ans = 0;
    while (i + 1 < n) {
        int dx = gx[i + 1] - sx[i];
        int dy = gy[i + 1] - sy[i];
        if (dx < 0) dx = -dx;
        if (dy < 0) dy = -dy;
        ans += dx + dy;
        ++i;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_path_cost_simple(const int *sx, const int *sy, const int *gx, const int *gy, int n)
{
    if (n <= 1) {
        return 0;
    }

    int m = n - 1;
    unsigned long vlmax = __riscv_vsetvl_e32m1((unsigned long)m);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < m; ) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(m - i));

        const vint32m1_t vsx = __riscv_vle32_v_i32m1(sx + i, vl);
        const vint32m1_t vsy = __riscv_vle32_v_i32m1(sy + i, vl);
        const vint32m1_t vgx1 = __riscv_vle32_v_i32m1(gx + i + 1, vl);
        const vint32m1_t vgy1 = __riscv_vle32_v_i32m1(gy + i + 1, vl);

        const vint32m1_t vdx = __riscv_vsub_vv_i32m1(vgx1, vsx, vl);
        const vint32m1_t vdy = __riscv_vsub_vv_i32m1(vgy1, vsy, vl);

        const vbool32_t mxneg = __riscv_vmslt_vx_i32m1_b32(vdx, 0, vl);
        const vint32m1_t vxneg = __riscv_vmul_vx_i32m1(vdx, -1, vl);
        const vint32m1_t vabsx = __riscv_vmerge_vvm_i32m1(vdx, vxneg, mxneg, vl);

        const vbool32_t myneg = __riscv_vmslt_vx_i32m1_b32(vdy, 0, vl);
        const vint32m1_t vyneg = __riscv_vmul_vx_i32m1(vdy, -1, vl);
        const vint32m1_t vabsy = __riscv_vmerge_vvm_i32m1(vdy, vyneg, myneg, vl);

        const vint32m1_t vsum = __riscv_vadd_vv_i32m1(vabsx, vabsy, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
