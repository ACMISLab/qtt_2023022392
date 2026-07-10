/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5857
 * Dataset record id: teacher::codenet_f678e593d89a99e9_simple_seed::grounded_direct_v1
 * sample_id: codenet_f678e593d89a99e9_simple_seed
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
int decode(const char *s, const int value_map[256]) {
    int ret = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        int cur = value_map[(unsigned char)s[i]];
        if (!cur) continue;

        int val;
        if (i == 0 || value_map[(unsigned char)s[i - 1]] > 0) {
            val = 1;
        } else {
            val = s[i - 1] - '0';
        }
        ret += val * cur;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode(const char *s, const int value_map[256])
{
    int n = 0;
    while (s[n] != '\0') {
        ++n;
    }
    if (n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int prev_cur = 1;
    int8_t prev_ch = 0;

    for (int i = 0; i < n; i += (int)vlmax) {
        const int remaining = n - i;
        const vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        const vint8mf4_t vch = __riscv_vle8_v_i8mf4_m(mvalid, (const int8_t *)(s + i), vlmax);
        const vint8mf4_t vch_prev = __riscv_vslide1up_vx_i8mf4(vch, prev_ch, vlmax);

        const vint32m1_t vch_i32 = __riscv_vsext_vf4_i32m1(vch, vlmax);
        const vint32m1_t vch_prev_i32 = __riscv_vsext_vf4_i32m1(vch_prev, vlmax);

        const vint32m1_t vidx_i32 = __riscv_vand_vx_i32m1(vch_i32, 0xff, vlmax);
        const vuint32m1_t vidx_u32 = __riscv_vreinterpret_v_i32m1_u32m1(vidx_i32);
        const vuint32m1_t vidx_bytes = __riscv_vsll_vx_u32m1(vidx_u32, 2, vlmax);

        const vint32m1_t vcur =
            __riscv_vluxei32_v_i32m1((const int32_t *)value_map, vidx_bytes, vlmax);
        const vint32m1_t vcur_prev = __riscv_vslide1up_vx_i32m1(vcur, prev_cur, vlmax);

        const vbool32_t mprevpos = __riscv_vmsgt_vx_i32m1_b32(vcur_prev, 0, vlmax);

        const vint32m1_t vval_else =
            __riscv_vsub_vx_i32m1(vch_prev_i32, (int32_t)'0', vlmax);
        const vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vlmax);
        const vint32m1_t vval = __riscv_vmerge_vvm_i32m1(vval_else, vones, mprevpos, vlmax);

        const vint32m1_t vcontrib = __riscv_vmul_vv_i32m1(vval, vcur, vlmax);
        vacc = __riscv_vadd_vv_i32m1_m(mvalid, vacc, vcontrib, vlmax);

        const int last_idx = i + (remaining < (int)vlmax ? remaining : (int)vlmax) - 1;
        prev_ch = (int8_t)s[last_idx];
        prev_cur = value_map[(unsigned char)prev_ch];
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t ret;
    __riscv_vse32_v_i32m1(&ret, vres, 1);
    return (int)ret;
}
