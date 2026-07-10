/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6254
 * Dataset record id: teacher::codenet_cbca44a867bdd83f_simple_seed::whitelist_strict_v1
 * sample_id: codenet_cbca44a867bdd83f_simple_seed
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
int simple_seed(int r, int c, const int f[r + 1][c + 1]) {
    int cont1 = 0;
    for (int i = 1; i <= c; i++) {
        int cont2 = 0;
        for (int j = 1; j <= r; j++) {
            if (f[j][i] == 1) {
                cont2++;
            }
        }
        cont1 += (cont2 > (r - cont2)) ? cont2 : (r - cont2);
    }
    return cont1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int r, int c, const int f[r + 1][c + 1]) {
    int cont1 = 0;

    for (int i = 1; i <= c; i++) {
        int cont2 = 0;

        if (r > 0) {
            const ptrdiff_t stride = (ptrdiff_t)(c + 1) * (ptrdiff_t)sizeof(int);
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)r);
            vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

            int j = 1;
            const int blk = (int)vlmax;
            const int limit = 1 + (r / blk) * blk;
            for (; j < limit; j += blk) {
                const int32_t *base = (const int32_t *)&f[j][i];
                vint32m1_t vx = __riscv_vlse32_v_i32m1(base, stride, vlmax);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vx, 1, vlmax);
                vuint32m1_t vincr = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vlmax), 1, m, vlmax);
                vacc = __riscv_vadd_vv_u32m1(vacc, vincr, vlmax);
            }

            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);
            vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
            cont2 = (int)__riscv_vmv_x_s_u32m1_u32(vred);

            for (; j <= r; ++j) {
                if (f[j][i] == 1) {
                    cont2++;
                }
            }
        }

        const int other = r - cont2;
        cont1 += (cont2 > other) ? cont2 : other;
    }

    return cont1;
}
