/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0982
 * Dataset record id: teacher::codenet_2160afbc56c68265_simple_seed::grounded_direct_v1
 * sample_id: codenet_2160afbc56c68265_simple_seed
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
int compute_simple_average(const int *restrict data, int n) {
    int sum = 0;
    int ave = 0;
    for (int i = 0; i < n; ++i) {
        sum += data[i];
    }
    if (n >= 2) {
        ave = sum / (n - 2);
    }
    return ave;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_simple_average(const int *restrict data, int n)
{
    int sum = 0;
    int ave = 0;

    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(data + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += (int)vl;
        }

        size_t vlred = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlred);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlred);

        int32_t tmp[1];
        __riscv_vse32_v_i32m1(tmp, red, 1);
        sum = (int)tmp[0];
    }

    if (n >= 2) {
        ave = sum / (n - 2);
    }
    return ave;
}
