/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7195
 * Dataset record id: teacher::codenet_bf65b3f0c4bd82df_simple_seed::whitelist_strict_v1
 * sample_id: codenet_bf65b3f0c4bd82df_simple_seed
 * split: val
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
int simple_seed_score(const int *turn, const int *a, int R, int C) {
    int ret = 0;
    for (int i = 0; i < C; i++) {
        int cnt = 0;
        for (int j = 0; j < R; j++) {
            int v = a[j * C + i];
            if ((turn[j] && v == 0) || (!turn[j] && v == 1)) {
                cnt++;
            }
        }
        ret += (cnt > (R - cnt)) ? cnt : (R - cnt);
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_score(const int *turn, const int *a, int R, int C)
{
    if (C <= 0 || R <= 0) return 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < C) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        const int *acol = a + i;
        for (int j = 0; j < R; ++j) {
            const int32_t *rowp = (const int32_t *)(acol + (int64_t)j * (int64_t)C);
            vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);

            vbool32_t m;
            if (turn[j]) {
                m = __riscv_vmseq_vx_i32m1_b32(vrow, 0, vl);
            } else {
                m = __riscv_vmseq_vx_i32m1_b32(vrow, 1, vl);
            }
            vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
        }

        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vcnt, R, vl);
        vint32m1_t vscore = __riscv_vmax_vv_i32m1(vcnt, vother, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vscore, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
