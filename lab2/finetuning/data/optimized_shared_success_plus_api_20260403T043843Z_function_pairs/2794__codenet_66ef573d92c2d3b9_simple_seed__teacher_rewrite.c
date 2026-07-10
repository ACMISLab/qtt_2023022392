/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2794
 * Dataset record id: teacher::codenet_66ef573d92c2d3b9_simple_seed::grounded_direct_v1
 * sample_id: codenet_66ef573d92c2d3b9_simple_seed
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
int update_combo_score(const int *restrict row, int width, int score) {
    int comboStart = width - 2;
    int comboEnd = width;
    while (comboEnd + 1 < 5 && row[comboEnd] == row[comboEnd + 1]) {
        comboEnd++;
    }
    score += row[comboStart] * (comboEnd - comboStart + 1);
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_combo_score(const int *restrict row, int width, int score)
{
    int comboStart = width - 2;
    int comboEnd = width;
    while (comboEnd + 1 < 5 && row[comboEnd] == row[comboEnd + 1]) {
        comboEnd++;
    }

    int count = comboEnd - comboStart + 1;
    int32_t x = (int32_t)row[comboStart];

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vrep = __riscv_vmv_v_x_i32m1(x, vl);
    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vrep, z, vl);
    int32_t inc;
    __riscv_vse32_v_i32m1(&inc, red, (size_t)1);
    score += (int)inc;
    return score;
}
