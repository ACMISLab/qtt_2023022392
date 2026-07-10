/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1187
 * Dataset record id: teacher::codenet_2a6be14c159c1ea1_simple_seed::grounded_direct_v1
 * sample_id: codenet_2a6be14c159c1ea1_simple_seed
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
int simple_seed(int *restrict higi, int *restrict low, int times) {
    for (int i = 0; i < times - 1; ++i) {
        for (int j = i + 1; j < times; ++j) {
            if (higi[i] < higi[j]) {
                int t = higi[i];
                higi[i] = higi[j];
                higi[j] = t;
            }
            if (low[i] > low[j]) {
                int t = low[i];
                low[i] = low[j];
                low[j] = t;
            }
        }
    }

    int num_h = 0;
    int num_l = 0;
    int num_k = 1;
    for (int i = 0; i < times; ++i) {
        int k = times - i - 1;
        num_h += higi[k] * num_k;
        num_l += low[k] * num_k;
        num_k *= 10;
    }

    return num_h - num_l;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict higi, int *restrict low, int times)
{
    for (int i = 0; i < times - 1; ++i) {
        for (int j = i + 1; j < times; ++j) {
            if (higi[i] < higi[j]) {
                int t = higi[i];
                higi[i] = higi[j];
                higi[j] = t;
            }
            if (low[i] > low[j]) {
                int t = low[i];
                low[i] = low[j];
                low[j] = t;
            }
        }
    }

    if (times <= 0) {
        return 0;
    }

    int32_t pow10[times];
    pow10[0] = 1;
    for (int i = 1; i < times; ++i) {
        pow10[i] = pow10[i - 1] * 10;
    }

    int32_t h_rev[times];
    int32_t l_rev[times];
    for (int i = 0; i < times; ++i) {
        int k = times - 1 - i;
        h_rev[i] = (int32_t)higi[k];
        l_rev[i] = (int32_t)low[k];
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)times);
    vint32m1_t acc_h = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t acc_l = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    int vec_limit = times - (times % (int)vl);
    for (; i < vec_limit; i += (int)vl) {
        vint32m1_t v_h = __riscv_vle32_v_i32m1((const int32_t *)(h_rev + i), vl);
        vint32m1_t v_l = __riscv_vle32_v_i32m1((const int32_t *)(l_rev + i), vl);
        vint32m1_t v_p = __riscv_vle32_v_i32m1((const int32_t *)(pow10 + i), vl);

        acc_h = __riscv_vadd_vv_i32m1(acc_h, __riscv_vmul_vv_i32m1(v_h, v_p, vl), vl);
        acc_l = __riscv_vadd_vv_i32m1(acc_l, __riscv_vmul_vv_i32m1(v_l, v_p, vl), vl);
    }

    vint32m1_t sum_h_vec = __riscv_vredsum_vs_i32m1_i32m1(acc_h, vzero, vl);
    vint32m1_t sum_l_vec = __riscv_vredsum_vs_i32m1_i32m1(acc_l, vzero, vl);
    int32_t num_h = __riscv_vmv_x_s_i32m1_i32(sum_h_vec);
    int32_t num_l = __riscv_vmv_x_s_i32m1_i32(sum_l_vec);

    for (; i < times; ++i) {
        num_h += h_rev[i] * pow10[i];
        num_l += l_rev[i] * pow10[i];
    }

    return (int)(num_h - num_l);
}
