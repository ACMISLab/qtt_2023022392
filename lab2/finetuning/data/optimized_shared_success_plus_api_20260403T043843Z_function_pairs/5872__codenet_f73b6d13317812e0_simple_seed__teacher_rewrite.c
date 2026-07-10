/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5872
 * Dataset record id: teacher::codenet_f73b6d13317812e0_simple_seed::grounded_direct_v1
 * sample_id: codenet_f73b6d13317812e0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int compute_senbei_score(const int *senbei, const int *f, int C, int R) {
    int total = 0;
    for (int c = 0; c < C; ++c) {
        int cnt = 0;
        int r = 0;
        int base = c * R;
        while (r < R) {
            cnt += (*(senbei + base + r) ^ *(f + r));
            ++r;
        }
        total += (cnt > (R - cnt)) ? cnt : (R - cnt);
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_senbei_score(const int *senbei, const int *f, int C, int R)
{
    if (C <= 0 || R <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)R);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    int total = 0;

    for (int c = 0; c < C; ++c) {
        int base = c * R;
        vint32m1_t vacc = vzero;

        int r = 0;
        for (; r + (int)vl <= R; r += (int)vl) {
            vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(senbei + base + r), vl);
            vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(f + r), vl);
            vint32m1_t vx = __riscv_vxor_vv_i32m1(vs, vf, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vx, vl);
        }

        int remaining = R - r;
        if (remaining > 0) {
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

            vint32m1_t vs_raw = __riscv_vle32_v_i32m1_m(
                m, (const int32_t *)(senbei + base + r), vl);
            vint32m1_t vf_raw = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(f + r), vl);

            vint32m1_t vs = __riscv_vmerge_vvm_i32m1(vzero, vs_raw, m, vl);
            vint32m1_t vf = __riscv_vmerge_vvm_i32m1(vzero, vf_raw, m, vl);

            vint32m1_t vx = __riscv_vxor_vv_i32m1(vs, vf, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vx, vl);
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        int32_t cnt;
        __riscv_vse32_v_i32m1(&cnt, red, 1);

        int other = R - (int)cnt;
        total += ((int)cnt > other) ? (int)cnt : other;
    }

    return total;
}
