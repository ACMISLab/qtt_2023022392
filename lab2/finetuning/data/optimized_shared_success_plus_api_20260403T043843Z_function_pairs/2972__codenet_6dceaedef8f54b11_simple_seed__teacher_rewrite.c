/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2972
 * Dataset record id: teacher::codenet_6dceaedef8f54b11_simple_seed::grounded_direct_v1
 * sample_id: codenet_6dceaedef8f54b11_simple_seed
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
int simple_seed(int H, int (*restrict x)[5]) {
    int score = 0;
    for (int i = 0; i < 500; ++i) {
        for (int j = 0; j < H; ++j) {
            int *restrict row = x[j];
            int v0 = row[0];
            int match = (v0 == row[1]) &&
                        (v0 == row[2]) &&
                        (v0 == row[3]) &&
                        (v0 == row[4]) &&
                        (v0 >= 1);
            score += match ? (v0 * 5) : 0;
            row[0] = match ? 0 : row[0];
            row[1] = match ? 0 : row[1];
            row[2] = match ? 0 : row[2];
            row[3] = match ? 0 : row[3];
            row[4] = match ? 0 : row[4];
        }
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int H, int (*restrict x)[5])
{
    int score = 0;

    const size_t vl5 = __riscv_vsetvl_e32m2(5);
    const vint32m2_t vzero = __riscv_vmv_v_x_i32m2(0, vl5);

    for (int i = 0; i < 500; ++i) {
        int matched_any = 0;

        for (int j = 0; j < H; ++j) {
            int *restrict row = x[j];
            int v0 = row[0];
            if (v0 < 1) continue;

            vint32m2_t vrow = __riscv_vle32_v_i32m2((const int32_t *)row, vl5);
            vint32m2_t vv0 = __riscv_vmv_v_x_i32m2(v0, vl5);
            vbool16_t meq = __riscv_vmseq_vv_i32m2_b16(vrow, vv0, vl5);
            size_t eqcnt = __riscv_vcpop_m_b16(meq, vl5);

            if ((int)eqcnt == 5) {
                score += v0 * 5;
                matched_any = 1;
                __riscv_vse32_v_i32m2((int32_t *)row, vzero, vl5);
            }
        }

        if (!matched_any) break;
    }

    return score;
}
