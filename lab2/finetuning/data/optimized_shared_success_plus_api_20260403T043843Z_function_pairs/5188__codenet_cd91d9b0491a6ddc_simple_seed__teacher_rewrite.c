/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5188
 * Dataset record id: teacher::codenet_cd91d9b0491a6ddc_simple_seed::grounded_direct_v1
 * sample_id: codenet_cd91d9b0491a6ddc_simple_seed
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
int sweep_sum_delta(const int *suretu, int cont, int k, int isBegin, int temp) {
    int i;
    if (isBegin == 1) {
        for (i = 0; i < k; i++) {
            temp += suretu[cont + i];
        }
    } else {
        for (i = 0; i < k; i++) {
            temp -= suretu[cont + i];
        }
    }
    return temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sweep_sum_delta(const int *suretu, int cont, int k, int isBegin, int temp)
{
    if (k <= 0) {
        return temp;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t v_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < k) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
        const int32_t *base = (const int32_t *)(suretu + cont + i);
        vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
        v_acc = __riscv_vadd_vv_i32m1(v_acc, v, vl);
        i += (int)vl;
    }

    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(v_acc, v_zero, vlmax);
    int32_t sum32 = 0;
    __riscv_vse32_v_i32m1(&sum32, v_red, 1);

    if (isBegin == 1) {
        temp += (int)sum32;
    } else {
        temp -= (int)sum32;
    }
    return temp;
}
