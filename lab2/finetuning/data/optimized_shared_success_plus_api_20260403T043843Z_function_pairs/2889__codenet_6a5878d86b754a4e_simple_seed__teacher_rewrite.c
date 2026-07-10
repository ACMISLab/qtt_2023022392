/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2889
 * Dataset record id: teacher::codenet_6a5878d86b754a4e_simple_seed::grounded_direct_v1
 * sample_id: codenet_6a5878d86b754a4e_simple_seed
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
int count_best_column_matches(int r, int c, const int osenbei[r][c]) {
    int cnt = 0;
    for (int i = 0; i < c; i++) {
        int tmp = 1;
        for (int j = 1; j < r; j++) {
            if (osenbei[j][i] == osenbei[0][i]) {
                tmp++;
            }
        }
        cnt += (tmp < r - tmp) ? (r - tmp) : tmp;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_best_column_matches(int r, int c, const int osenbei[r][c])
{
    if (c <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vacc_sum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= c; i += (int)vlmax) {
        const int32_t *row0p = (const int32_t *)(const void *)&osenbei[0][i];
        vint32m1_t vref = __riscv_vle32_v_i32m1(row0p, vlmax);

        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(1, vlmax);
        for (int j = 1; j < r; ++j) {
            const int32_t *rowjp = (const int32_t *)(const void *)&osenbei[j][i];
            vint32m1_t vrow = __riscv_vle32_v_i32m1(rowjp, vlmax);

            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vrow, vref, vlmax);
            vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vlmax);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vinc, vlmax);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vlmax);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vr, vcnt, vlmax);
        vint32m1_t vbest = __riscv_vmax_vv_i32m1(vcnt, vother, vlmax);
        vacc_sum = __riscv_vadd_vv_i32m1(vacc_sum, vbest, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc_sum, vzero, vlmax);
    int cnt = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < c; ++i) {
        int tmp = 1;
        for (int j = 1; j < r; ++j) {
            if (osenbei[j][i] == osenbei[0][i]) {
                tmp++;
            }
        }
        int other = r - tmp;
        cnt += (tmp < other) ? other : tmp;
    }

    return cnt;
}
