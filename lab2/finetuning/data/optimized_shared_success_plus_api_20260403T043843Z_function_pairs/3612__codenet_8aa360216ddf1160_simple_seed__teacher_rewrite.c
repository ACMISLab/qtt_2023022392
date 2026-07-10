/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3612
 * Dataset record id: teacher::codenet_8aa360216ddf1160_simple_seed::grounded_direct_v1
 * sample_id: codenet_8aa360216ddf1160_simple_seed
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
int count_greater_than(const int *arr, int n, int threshold){
    int i = 0;
    int count = 0;
    while(i < n){
        int v = arr[i];
        count += (v > threshold);
        i++;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_greater_than(const int *arr, int n, int threshold)
{
    if (n <= 0) return 0;

    const int32_t *base = (const int32_t *)arr;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const int vlmax_i = (int)vlmax;

    if ((size_t)n < vlmax) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, (int32_t)threshold, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t inc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(inc, vzero, vl);
        int32_t cnt = 0;
        __riscv_vse32_v_i32m1(&cnt, red, 1);
        return (int)cnt;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + vlmax_i <= n; i += vlmax_i) {
        const size_t vl = vlmax;
        vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);
        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, (int32_t)threshold, vl);
        vint32m1_t inc = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, inc, vl);
    }

    int count = 0;
    for (; i < n; ++i) {
        count += (base[i] > threshold);
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t vec_count = 0;
    __riscv_vse32_v_i32m1(&vec_count, red, 1);
    count += (int)vec_count;
    return count;
}
