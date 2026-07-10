/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5718
 * Dataset record id: teacher::codenet_ea14832ce15e0da2_simple_seed::grounded_direct_v1
 * sample_id: codenet_ea14832ce15e0da2_simple_seed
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
int hiniti(const int *month_cost, int y, int m, int d){
    int result = d;
    int total = y * 10 + m;
    for(int i = 0; i < total; ++i){
        result += month_cost[i];
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int hiniti(const int *month_cost, int y, int m, int d)
{
    int total = y * 10 + m;
    if (total <= 0) {
        return d;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    if ((size_t)total <= vlmax) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)total);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)month_cost, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v, vzero, vl);

        int32_t tmp;
        __riscv_vse32_v_i32m1(&tmp, red, (size_t)1);
        return d + (int)tmp;
    }

    const int vstep = (int)vlmax;
    const int vec_n = (vstep > 0) ? (total - (total % vstep)) : 0;

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < vec_n; i += vstep) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(month_cost + i), vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    int tail_sum = 0;
    for (int i = vec_n; i < total; ++i) {
        tail_sum += month_cost[i];
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t tmp;
    __riscv_vse32_v_i32m1(&tmp, red, (size_t)1);
    return d + (int)tmp + tail_sum;
}
