/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4526
 * Dataset record id: teacher::codenet_aeeaac3f1484236e_simple_seed::grounded_direct_v1
 * sample_id: codenet_aeeaac3f1484236e_simple_seed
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
int update_mn_from_pattern(const int *senbei, const int *how, int r, int c, int mn) {
    int sum = 0;
    for (int j = 0; j < c; j++) {
        int f = 0, t = 0;
        for (int i = 0; i < r; i++) {
            if ((senbei[i * c + j] ^ how[i]) != 0) {
                t++;
            } else {
                f++;
            }
        }
        sum += (t < f) ? t : f;
    }
    if (mn > sum) {
        mn = sum;
    }
    return mn;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_mn_from_pattern(const int *senbei, const int *how, int r, int c, int mn)
{
    int sum = 0;
    if (c <= 0 || r <= 0) {
        if (mn > 0) mn = 0;
        return mn;
    }

    const int32_t *senbei32 = (const int32_t *)senbei;
    const int32_t *how32 = (const int32_t *)how;

    size_t vl = __riscv_vsetvl_e32m1((size_t)c);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = vzero;

    for (int j = 0; j < c; j += (int)vl) {
        size_t remaining = (size_t)c - (size_t)j;
        vbool32_t mcol = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);
        vint32m1_t vt = vzero;

        for (int i = 0; i < r; ++i) {
            int32_t hi = how32[i];
            const int32_t *row = senbei32 + (ptrdiff_t)i * (ptrdiff_t)c + j;

            vint32m1_t vs = __riscv_vle32_v_i32m1_m(mcol, row, vl);
            vint32m1_t vhi = __riscv_vmv_v_x_i32m1(hi, vl);
            vint32m1_t vx = __riscv_vxor_vv_i32m1(vs, vhi, vl);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vx, 0, vl);
            vbool32_t minc = __riscv_vmand_mm_b32(mcol, mnz, vl);

            vint32m1_t vflag = __riscv_vmerge_vxm_i32m1(vzero, 1, minc, vl);
            vt = __riscv_vadd_vv_i32m1(vt, vflag, vl);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t vf = __riscv_vsub_vv_i32m1(vr, vt, vl);
        vint32m1_t vmin = __riscv_vmin_vv_i32m1(vt, vf, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmin, vl);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    sum = __riscv_vmv_x_s_i32m1_i32(vred);

    if (mn > sum) mn = sum;
    return mn;
}
