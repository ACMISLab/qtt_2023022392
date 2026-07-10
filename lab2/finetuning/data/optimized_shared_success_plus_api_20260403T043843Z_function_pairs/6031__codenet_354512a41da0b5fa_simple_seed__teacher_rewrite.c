/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6031
 * Dataset record id: teacher::codenet_354512a41da0b5fa_simple_seed::whitelist_strict_v1
 * sample_id: codenet_354512a41da0b5fa_simple_seed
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
int max(int *restrict x, int *restrict MAX, int l) {
    int mae = 0;
    int place = 1;

    for (int k = 1; k < l; ++k) {
        place *= 10;
    }

    for (int j = 0; j < l; ++j) {
        int i = x[0];
        int tmp = 0;

        for (int t = 0; t < l; ++t) {
            int xt = x[t];
            int take = (i <= xt);
            i = take ? xt : i;
            tmp = take ? t : tmp;
        }

        x[tmp] = 0;
        MAX[j] = i;
        mae += i * place;
        place /= 10;
    }

    return mae;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max(int *restrict x, int *restrict MAX, int l)
{
    int mae = 0;
    int place = 1;

    if (l <= 0) {
        return 0;
    }

    for (int k = 1; k < l; ++k) {
        place *= 10;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const long long key_min = (-9223372036854775807LL - 1);

    for (int j = 0; j < l; ++j) {
        vint64m2_t vmax = __riscv_vmv_v_x_i64m2(key_min, vlmax);
        for (int t = 0; t < l;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(l - t));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + t), vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)t, vl);
            vint32m1_t vidx_s = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);

            vint64m2_t vval = __riscv_vsext_vf2_i64m2(vx, vl);
            vint64m2_t vidx64 = __riscv_vwadd_vx_i64m2(vidx_s, 0, vl);
            vint64m2_t vkey = __riscv_vor_vv_i64m2(__riscv_vsll_vx_i64m2(vval, 32, vl), vidx64, vl);
            vmax = __riscv_vmax_vv_i64m2(vmax, vkey, vl);

            t += (int)vl;
        }

        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(key_min, 1);
        long long key = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredmax_vs_i64m2_i64m1(vmax, vinit, vlmax));
        int i = (int)(key >> 32);
        int tmp = (int)(uint32_t)(unsigned long long)key;

        x[tmp] = 0;
        MAX[j] = i;
        mae += i * place;
        place /= 10;
    }

    return mae;
}
