/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5036
 * Dataset record id: teacher::codenet_c536f1f7620f6ed8_simple_seed::grounded_direct_v1
 * sample_id: codenet_c536f1f7620f6ed8_simple_seed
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
int solve(const int *arr, int n, int x, int y) {
    int res = 0;
    for (int i = 0; i < n; ++i) {
        int base = arr[i];
        int lhs = base * (100 + x) / 100;
        int rhs = base * (100 + y) / 100;
        if (lhs == n && rhs > res) {
            res = rhs;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *arr, int n, int x, int y)
{
    if (n <= 0) return 0;

    const int scale_x = 100 + x;
    const int scale_y = 100 + y;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmax_rhs = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    size_t n_sz = (size_t)n;
    for (; i + vlmax <= n_sz; i += vlmax) {
        vint32m1_t vbase = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vlmax);
        vint32m1_t vlhs_num = __riscv_vmul_vx_i32m1(vbase, (int32_t)scale_x, vlmax);
        vint32m1_t vrhs_num = __riscv_vmul_vx_i32m1(vbase, (int32_t)scale_y, vlmax);

        vint32m1_t vlhs = __riscv_vdiv_vx_i32m1(vlhs_num, 100, vlmax);
        vint32m1_t vrhs = __riscv_vdiv_vx_i32m1(vrhs_num, 100, vlmax);

        vbool32_t mask = __riscv_vmseq_vx_i32m1_b32(vlhs, (int32_t)n, vlmax);
        vmax_rhs = __riscv_vmax_vv_i32m1_m(mask, vmax_rhs, vrhs, vlmax);
    }

    size_t remaining = n_sz - i;
    if (remaining) {
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vbool32_t mask_tail = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vint32m1_t vbase =
            __riscv_vle32_v_i32m1_m(mask_tail, (const int32_t *)(arr + i), vlmax);
        vint32m1_t vlhs_num = __riscv_vmul_vx_i32m1(vbase, (int32_t)scale_x, vlmax);
        vint32m1_t vrhs_num = __riscv_vmul_vx_i32m1(vbase, (int32_t)scale_y, vlmax);

        vint32m1_t vlhs = __riscv_vdiv_vx_i32m1(vlhs_num, 100, vlmax);
        vint32m1_t vrhs = __riscv_vdiv_vx_i32m1(vrhs_num, 100, vlmax);

        vbool32_t mask_eq = __riscv_vmseq_vx_i32m1_b32(vlhs, (int32_t)n, vlmax);
        vbool32_t mask = __riscv_vmand_mm_b32(mask_tail, mask_eq, vlmax);
        vmax_rhs = __riscv_vmax_vv_i32m1_m(mask, vmax_rhs, vrhs, vlmax);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax_rhs, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
