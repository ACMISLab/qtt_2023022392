/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6293
 * Dataset record id: teacher::codenet_fa445abffd22434b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_fa445abffd22434b_simple_seed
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
int simple_seed(int row[restrict static 5], int score) {
    int c = 1;
    int index = 0;
    int end = 0;
    int delnum = 0;

    for (int j = 0; j < 4; ++j) {
        int same = (row[j] == row[j + 1]);
        c = same ? (c + 1) : 1;
        if (c >= 3) {
            delnum = row[j];
            index = j - c + 1;
            end = j;
        }
    }

    for (int j = index; j <= end + 1; ++j) {
        int hit = (row[j] == delnum);
        score += hit * delnum;
        row[j] = hit ? 0 : row[j];
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int row[restrict static 5], int score)
{
    int c = 1;
    int index = 0;
    int end = 0;
    int delnum = 0;

    for (int j = 0; j < 4; ++j) {
        int same = (row[j] == row[j + 1]);
        c = same ? (c + 1) : 1;
        if (c >= 3) {
            delnum = row[j];
            index = j - c + 1;
            end = j;
        }
    }

    int j = index;
    int remaining = (end + 1) - index + 1;
    if (remaining > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
            vbool32_t m_hit = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)delnum, vl);
            vacc = __riscv_vadd_vx_i32m1_m(m_hit, vacc, (int32_t)delnum, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1_m(m_hit, (int32_t *)(row + j), vzero, vl);
            j += (int)vl;
            remaining -= (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        score += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    return score;
}
