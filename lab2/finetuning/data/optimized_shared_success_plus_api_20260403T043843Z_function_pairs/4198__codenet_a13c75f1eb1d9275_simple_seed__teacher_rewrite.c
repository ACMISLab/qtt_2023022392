/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4198
 * Dataset record id: teacher::codenet_a13c75f1eb1d9275_simple_seed::grounded_direct_v1
 * sample_id: codenet_a13c75f1eb1d9275_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int digit_score_gap(const int *b) {
    int max_score = 0;
    int min_score = 0;
    for (int i = 0; i < 10; ++i) {
        int count = b[i];
        max_score += (9 - i) * count;
        min_score += i * count;
    }
    return max_score - min_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_score_gap(const int *b)
{
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < 10) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - i));

        const vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + i), vl);

        const vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t idx_u = __riscv_vadd_vx_u32m1(vid_u, (uint32_t)i, vl);
        const vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(idx_u);

        const vint32m1_t two_idx = __riscv_vsll_vx_i32m1(idx, 1, vl);
        const vint32m1_t coeff = __riscv_vrsub_vx_i32m1(two_idx, 9, vl); // 9 - 2*idx

        const vint32m1_t vprod = __riscv_vmul_vv_i32m1(vb, coeff, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);

        i += (int)vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, red, 1);
    return (int)sum;
}
