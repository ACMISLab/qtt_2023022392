/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6195
 * Dataset record id: teacher::codenet_a960fd609e55cf99_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a960fd609e55cf99_simple_seed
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
int simple_seed(int r, int c, const int ary[r][c], const int rev[r]) {
    int ret = 0;
    for (int j = 0; j < c; j++) {
        int count0 = 0;
        int count1 = 0;
        for (int i = 0; i < r; i++) {
            if ((ary[i][j] ^ rev[i]) == 0) {
                count0++;
            } else {
                count1++;
            }
        }
        if (count0 > count1) {
            ret += count0;
        } else {
            ret += count1;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int r, int c, const int ary[r][c], const int rev[r])
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)c);
    vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vacc_total = vzero;
    vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);

    int j = 0;
    while (j < c) {
        int remaining = c - j;
        vbool32_t mcol = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)remaining, vl);

        vint32m1_t vcnt = vzero;
        for (int i = 0; i < r; i++) {
            int rev_i = rev[i];
            vint32m1_t vrow = __riscv_vle32_v_i32m1_m(mcol, (const int32_t *)&ary[i][j], vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vrow, rev_i, vl);

            vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
            vinc = __riscv_vmerge_vvm_i32m1(vzero, vinc, mcol, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vinc, vl);
        }

        vint32m1_t vother = __riscv_vsub_vv_i32m1(vr, vcnt, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcnt, vother, vl);
        vmax = __riscv_vmerge_vvm_i32m1(vzero, vmax, mcol, vl);
        vacc_total = __riscv_vadd_vv_i32m1(vacc_total, vmax, vl);

        j += (int)vl;
    }

    vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vacc_total, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vtot);
}
