/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6145
 * Dataset record id: teacher::codenet_8abcf917967984f3_simple_seed::whitelist_strict_v1
 * sample_id: codenet_8abcf917967984f3_simple_seed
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
int count(int flag, const int *F, int R, int C) {
    int ans = 0;
    for (int y = 0; y < R; y++) {
        int flip = (flag >> y) & 1;
        for (int x = 0; x < C; x++) {
            int v = F[y * C + x];
            if (flip) {
                v = !v;
            }
            ans += v;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count(int flag, const int *F, int R, int C)
{
    if (R <= 0 || C <= 0) return 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int ans = 0;
    for (int y = 0; y < R; y++) {
        int flip = (flag >> y) & 1;
        const int *row = F + (ptrdiff_t)y * (ptrdiff_t)C;

        vint32m1_t vacc = vzero;
        int x = 0;
        for (; x + (int)vlmax <= C; x += (int)vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + x), vlmax);
            if (!flip) {
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            } else {
                vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(v, 0, vlmax);
                vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, mz, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, inc, vlmax);
            }
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t partial = 0;
        __riscv_vse32_v_i32m1(&partial, red, 1);
        ans += (int)partial;

        for (; x < C; x++) {
            int v = row[x];
            ans += flip ? !v : v;
        }
    }
    return ans;
}
