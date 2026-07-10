/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3482
 * Dataset record id: teacher::codenet_84782cf151e4ef36_simple_seed::grounded_direct_v1
 * sample_id: codenet_84782cf151e4ef36_simple_seed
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
void find_center_run_bounds(int H, const int (*restrict a)[5], int *restrict left, int *restrict right) {
    for (int i = 0; i < H; ++i) {
        int l = -1;
        int r = -1;
        const int center = a[i][2];

        if (center != -1) {
            l = 2;
            r = 2;
            while (l > 0 && a[i][l - 1] == center) {
                --l;
            }
            while (r < 4 && a[i][r + 1] == center) {
                ++r;
            }
        }

        left[i] = l;
        right[i] = r;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find_center_run_bounds(int H, const int (*restrict a)[5], int *restrict left, int *restrict right)
{
    ptrdiff_t row_byte_stride = (ptrdiff_t)5 * (ptrdiff_t)sizeof(int32_t);

    for (int i = 0; i < H; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(H - i));

        const int32_t *base = (const int32_t *)&a[i][0];
        vint32m1_t v0 = __riscv_vlse32_v_i32m1(base + 0, row_byte_stride, vl);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1(base + 1, row_byte_stride, vl);
        vint32m1_t v2 = __riscv_vlse32_v_i32m1(base + 2, row_byte_stride, vl);
        vint32m1_t v3 = __riscv_vlse32_v_i32m1(base + 3, row_byte_stride, vl);
        vint32m1_t v4 = __riscv_vlse32_v_i32m1(base + 4, row_byte_stride, vl);

        vbool32_t mcenter = __riscv_vmsne_vx_i32m1_b32(v2, -1, vl);

        vint32m1_t vl2 = __riscv_vmv_v_x_i32m1(2, vl);
        vint32m1_t vl1 = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vl0 = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t m1eq = __riscv_vmseq_vv_i32m1_b32(v1, v2, vl);
        vint32m1_t vleft = __riscv_vmerge_vvm_i32m1(vl2, vl1, m1eq, vl);
        vint32m1_t v0p1 = __riscv_vadd_vx_i32m1(v0, 1, vl);
        vint32m1_t v2_m0 = __riscv_vmerge_vvm_i32m1(v0p1, v2, m1eq, vl);
        vbool32_t mleft0 = __riscv_vmseq_vv_i32m1_b32(v0, v2_m0, vl);
        vleft = __riscv_vmerge_vvm_i32m1(vleft, vl0, mleft0, vl);

        vint32m1_t vr2 = __riscv_vmv_v_x_i32m1(2, vl);
        vint32m1_t vr3 = __riscv_vmv_v_x_i32m1(3, vl);
        vint32m1_t vr4 = __riscv_vmv_v_x_i32m1(4, vl);
        vbool32_t m3eq = __riscv_vmseq_vv_i32m1_b32(v3, v2, vl);
        vint32m1_t vright = __riscv_vmerge_vvm_i32m1(vr2, vr3, m3eq, vl);
        vint32m1_t v4p1 = __riscv_vadd_vx_i32m1(v4, 1, vl);
        vint32m1_t v2_m4 = __riscv_vmerge_vvm_i32m1(v4p1, v2, m3eq, vl);
        vbool32_t mright4 = __riscv_vmseq_vv_i32m1_b32(v4, v2_m4, vl);
        vright = __riscv_vmerge_vvm_i32m1(vright, vr4, mright4, vl);

        vint32m1_t vminus1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vleft = __riscv_vmerge_vvm_i32m1(vminus1, vleft, mcenter, vl);
        vright = __riscv_vmerge_vvm_i32m1(vminus1, vright, mcenter, vl);

        __riscv_vse32_v_i32m1((int32_t *)(left + i), vleft, vl);
        __riscv_vse32_v_i32m1((int32_t *)(right + i), vright, vl);

        i += (int)vl;
    }
}
