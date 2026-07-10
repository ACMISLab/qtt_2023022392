/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6817
 * Dataset record id: teacher::codenet_58e37b3cfc57cb93_simple_seed::grounded_direct_v1
 * sample_id: codenet_58e37b3cfc57cb93_simple_seed
 * split: val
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
int compute_min_from_pairs(int E, const int *pairs, int n) {
    int ans = 3000000;
    for (int i = 0; i < n; ++i) {
        int y = pairs[2 * i];
        int z = pairs[2 * i + 1];
        int x = E - y * y - z * z * z;
        int cand = x + y + z;
        ans = (x >= 0 && cand < ans) ? cand : ans;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_min_from_pairs(int E, const int *pairs, int n)
{
    const int32_t init = 3000000;
    if (n <= 0) return (int)init;

    const ptrdiff_t stride = (ptrdiff_t)(2 * (ptrdiff_t)sizeof(int32_t));

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(init, vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        int rem = n - i;
        const int32_t *base = (const int32_t *)pairs + (2 * i);

        vbool32_t in_range = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

        vint32m1_t vy = __riscv_vlse32_v_i32m1_m(in_range, base, stride, vlmax);
        vint32m1_t vz = __riscv_vlse32_v_i32m1_m(in_range, base + 1, stride, vlmax);

        vint32m1_t vy2 = __riscv_vmul_vv_i32m1(vy, vy, vlmax);
        vint32m1_t vz2 = __riscv_vmul_vv_i32m1(vz, vz, vlmax);
        vint32m1_t vz3 = __riscv_vmul_vv_i32m1(vz2, vz, vlmax);

        vint32m1_t vx = __riscv_vmv_v_x_i32m1((int32_t)E, vlmax);
        vx = __riscv_vsub_vv_i32m1(vx, vy2, vlmax);
        vx = __riscv_vsub_vv_i32m1(vx, vz3, vlmax);

        vint32m1_t vcand = __riscv_vadd_vv_i32m1(vx, vy, vlmax);
        vcand = __riscv_vadd_vv_i32m1(vcand, vz, vlmax);

        vbool32_t mask_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vlmax);
        vbool32_t x_nonneg = __riscv_vmnot_m_b32(mask_neg, vlmax);

        vbool32_t valid = __riscv_vmand_mm_b32(in_range, x_nonneg, vlmax);
        vbool32_t invalid = __riscv_vmnot_m_b32(valid, vlmax);

        vint32m1_t vcand_f = __riscv_vmerge_vxm_i32m1(vcand, init, invalid, vlmax);
        vbest = __riscv_vmin_vv_i32m1(vbest, vcand_f, vlmax);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(init, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
