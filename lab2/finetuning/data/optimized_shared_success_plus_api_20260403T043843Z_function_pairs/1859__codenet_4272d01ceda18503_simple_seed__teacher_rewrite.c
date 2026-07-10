/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1859
 * Dataset record id: teacher::codenet_4272d01ceda18503_simple_seed::grounded_direct_v1
 * sample_id: codenet_4272d01ceda18503_simple_seed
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
void solve_simple_seed(const int *restrict Y, const int *restrict M, int *restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        const int y = Y[i];
        const int m = M[i];
        int keika = 0;

        for (int j = 1; j < y; ++j) {
            keika += (j % 3 == 0) ? 200 : 195;
        }

        const int add20 = (y % 3 == 0) ? 20 : 0;
        for (int j = 1; j < m; ++j) {
            keika += add20;
        }

        out[i] = keika;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve_simple_seed(const int *restrict Y, const int *restrict M, int *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(Y + i), vl);
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(M + i), vl);

        vint32m1_t vy_eff = __riscv_vsub_vx_i32m1(vy, 1, vl);
        vy_eff = __riscv_vmax_vx_i32m1(vy_eff, 0, vl);
        vint32m1_t vm_eff = __riscv_vsub_vx_i32m1(vm, 1, vl);
        vm_eff = __riscv_vmax_vx_i32m1(vm_eff, 0, vl);

        vint32m1_t vk = __riscv_vdiv_vx_i32m1(vy_eff, 3, vl);

        vint32m1_t qy = __riscv_vdiv_vx_i32m1(vy, 3, vl);
        vint32m1_t rem = __riscv_vsub_vv_i32m1(vy, __riscv_vmul_vx_i32m1(qy, 3, vl), vl);
        vbool32_t my0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
        vint32m1_t vadd20 = __riscv_vmv_v_x_i32m1(0, vl);
        vadd20 = __riscv_vadd_vx_i32m1_m(my0, vadd20, 20, vl);

        vint32m1_t vterm2 = __riscv_vmul_vv_i32m1(vm_eff, vadd20, vl);

        vint32m1_t vbase = __riscv_vmul_vx_i32m1(vy_eff, 195, vl);
        vint32m1_t vk5 = __riscv_vmul_vx_i32m1(vk, 5, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vbase, vk5, vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vsum, vterm2, vl);

        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);
        i += (int)vl;
    }
}
