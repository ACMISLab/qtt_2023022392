/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1082
 * Dataset record id: teacher::codenet_263686cd8e844e17_simple_seed::grounded_direct_v1
 * sample_id: codenet_263686cd8e844e17_simple_seed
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
int isSumSame(const int *restrict s1, int n1, const int *restrict s2, int n2) {
    int t_sum = 0;
    int h_sum = 0;

    for (int i = 0; i < n1; ++i) {
        t_sum += s1[i];
    }
    for (int i = 0; i < n2; ++i) {
        h_sum += s2[i];
    }

    return t_sum == h_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isSumSame(const int *restrict s1, int n1, const int *restrict s2, int n2)
{
    int32_t t_sum = 0;
    int32_t h_sum = 0;

    if (n1 > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        int step = (int)vlmax;
        int vec_stop = (n1 / step) * step;

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int i = 0; i < vec_stop; i += step) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(s1 + i), vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        __riscv_vse32_v_i32m1(&t_sum, red, 1);

        for (int i = vec_stop; i < n1; ++i) {
            t_sum += s1[i];
        }
    }

    if (n2 > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        int step = (int)vlmax;
        int vec_stop = (n2 / step) * step;

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int i = 0; i < vec_stop; i += step) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(s2 + i), vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        __riscv_vse32_v_i32m1(&h_sum, red, 1);

        for (int i = vec_stop; i < n2; ++i) {
            h_sum += s2[i];
        }
    }

    return t_sum == h_sum;
}
