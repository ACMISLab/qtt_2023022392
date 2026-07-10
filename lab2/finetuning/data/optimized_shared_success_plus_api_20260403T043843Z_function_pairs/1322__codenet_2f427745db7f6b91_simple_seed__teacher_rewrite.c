/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1322
 * Dataset record id: teacher::codenet_2f427745db7f6b91_simple_seed::grounded_direct_v1
 * sample_id: codenet_2f427745db7f6b91_simple_seed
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
int simple_seed(int *restrict row, int j, int end, int score) {
    if (end - j >= 2) {
        score += row[j] * (end - j + 1);
        for (int k = j; k <= end; ++k) {
            row[k] = -k;
        }
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict row, int j, int end, int score)
{
    if (end - j >= 2) {
        int n = end - j + 1;
        score += row[j] * n;

        size_t i = 0;
        while (i < (size_t)n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)n - i);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)(j + (int)i), vl);
            vuint32m1_t vnegk = __riscv_vmul_vx_u32m1(vk, (uint32_t)-1, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(row + j + (int)i), vnegk, vl);
            i += vl;
        }
    }
    return score;
}
