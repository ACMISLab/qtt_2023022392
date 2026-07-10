/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2546
 * Dataset record id: teacher::codenet_5bdfe541eb947104_simple_seed::grounded_direct_v1
 * sample_id: codenet_5bdfe541eb947104_simple_seed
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
int find_maximum_scaled_pair_sum(const int *arr, int n, int S, int X, int Y) {
    int maximum = 0;
    for (int i = 0; i + 1 < n; ++i) {
        int a = arr[i];
        int b = arr[i + 1];
        int lhs = a * (100 + X) / 100 + b * (100 + X) / 100;
        int s0 = a * (100 + Y) / 100 + b * (100 + Y) / 100;
        if (lhs == S && s0 > maximum) {
            maximum = s0;
        }
    }
    return maximum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_maximum_scaled_pair_sum(const int *arr, int n, int S, int X, int Y)
{
    if (n <= 1) {
        return 0;
    }

    const int32_t *arr32 = (const int32_t *)arr;
    const int limit = n - 1;
    const int32_t kx = (int32_t)(100 + X);
    const int32_t ky = (int32_t)(100 + Y);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vmax_acc = vzero;

    for (int i = 0; i < limit; i += (int)vlmax) {
        size_t rem = (size_t)(limit - i);
        vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

        vint32m1_t va = __riscv_vle32_v_i32m1_m(mvalid, arr32 + i, vlmax);
        vint32m1_t vb = __riscv_vle32_v_i32m1_m(mvalid, arr32 + i + 1, vlmax);

        vint32m1_t vax = __riscv_vmul_vx_i32m1(va, kx, vlmax);
        vint32m1_t vbx = __riscv_vmul_vx_i32m1(vb, kx, vlmax);
        vint32m1_t vax_d = __riscv_vdiv_vx_i32m1(vax, 100, vlmax);
        vint32m1_t vbx_d = __riscv_vdiv_vx_i32m1(vbx, 100, vlmax);
        vint32m1_t vlhs = __riscv_vadd_vv_i32m1(vax_d, vbx_d, vlmax);

        vbool32_t msum = __riscv_vmseq_vx_i32m1_b32(vlhs, (int32_t)S, vlmax);
        vbool32_t m = __riscv_vmand_mm_b32(mvalid, msum, vlmax);

        vint32m1_t vay = __riscv_vmul_vx_i32m1(va, ky, vlmax);
        vint32m1_t vby = __riscv_vmul_vx_i32m1(vb, ky, vlmax);
        vint32m1_t vay_d = __riscv_vdiv_vx_i32m1(vay, 100, vlmax);
        vint32m1_t vby_d = __riscv_vdiv_vx_i32m1(vby, 100, vlmax);
        vint32m1_t vs0 = __riscv_vadd_vv_i32m1(vay_d, vby_d, vlmax);

        vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vzero, vs0, m, vlmax);
        vmax_acc = __riscv_vmax_vv_i32m1(vmax_acc, vcand, vlmax);
    }

    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax_acc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
