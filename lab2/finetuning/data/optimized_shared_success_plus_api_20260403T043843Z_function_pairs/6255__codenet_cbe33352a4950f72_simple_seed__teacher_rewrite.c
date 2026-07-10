/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6255
 * Dataset record id: teacher::codenet_cbe33352a4950f72_simple_seed::whitelist_strict_v1
 * sample_id: codenet_cbe33352a4950f72_simple_seed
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
int simple_seed(const int *map, int W, int H) {
    int res = 0;
    for (int x = 0; x < W; ++x) {
        int c = 0;
        for (int y = 0; y < H; ++y) {
            c += map[x * H + y] ? 1 : 0;
        }
        res += (c > (H - c)) ? c : (H - c);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *map, int W, int H) {
    int res = 0;
    if (W <= 0 || H <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)H);

    for (int x = 0; x < W; ++x) {
        int c = 0;
        const int32_t *col = (const int32_t *)(map + x * H);

        vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

        int y = 0;
        const int blk = (int)vlmax;
        const int limit = H - (H % blk);
        for (; y < limit; y += blk) {
            vint32m1_t vx = __riscv_vle32_v_i32m1(col + y, vlmax);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vx, 0, vlmax);
            vuint32m1_t vincr = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vlmax), 1, m, vlmax);
            vacc = __riscv_vadd_vv_u32m1(vacc, vincr, vlmax);
        }

        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);
        vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
        c = (int)__riscv_vmv_x_s_u32m1_u32(vred);

        for (; y < H; ++y) {
            c += col[y] ? 1 : 0;
        }

        const int hc = H - c;
        res += (c > hc) ? c : hc;
    }

    return res;
}
