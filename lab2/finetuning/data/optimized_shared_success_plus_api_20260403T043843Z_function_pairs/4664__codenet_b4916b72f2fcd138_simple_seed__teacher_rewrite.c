/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4664
 * Dataset record id: teacher::codenet_b4916b72f2fcd138_simple_seed::grounded_direct_v1
 * sample_id: codenet_b4916b72f2fcd138_simple_seed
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
int find_min_pair_sum(const int *t_card, const int *h_card, int t_cardnum, int h_cardnum, int diff) {
    int sum = 1000;
    int total = t_cardnum * h_cardnum;
    for (int idx = 0; idx < total; ++idx) {
        int i = idx / h_cardnum;
        int j = idx - i * h_cardnum;
        int point = t_card[i] - h_card[j];
        int pair_sum = t_card[i] + h_card[j];
        if (point == diff / 2 && pair_sum < sum) {
            sum = pair_sum;
        }
    }
    if (sum == 1000) {
        return -1;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_min_pair_sum(const int *t_card, const int *h_card, int t_cardnum, int h_cardnum, int diff)
{
    int sum = 1000;
    const int half = diff / 2;

    if (t_cardnum <= 0 || h_cardnum <= 0) {
        return -1;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)h_cardnum);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1((int32_t)sum, vlmax);

    for (int i = 0; i < t_cardnum; ++i) {
        const int32_t ti = (int32_t)t_card[i];
        for (int j = 0; j < h_cardnum; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h_cardnum - j));

            vint32m1_t vh = __riscv_vle32_v_i32m1((const int32_t *)(h_card + j), vl);
            vint32m1_t vpoint = __riscv_vrsub_vx_i32m1(vh, ti, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vpoint, (int32_t)half, vl);
            vint32m1_t vpair = __riscv_vadd_vx_i32m1(vh, ti, vl);
            vbest = __riscv_vmin_vv_i32m1_m(m, vbest, vpair, vl);

            j += (int)vl;
        }
    }

    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)sum, vlmax);
    const vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
    sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    if (sum == 1000) {
        return -1;
    }
    return sum;
}
