/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3332
 * Dataset record id: teacher::codenet_7ea2d098321e8b7f_simple_seed::grounded_direct_v1
 * sample_id: codenet_7ea2d098321e8b7f_simple_seed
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
int normalize_and_count(int *arr, int N) {
    int cou = 0;
    for (int i = 0; i < N; ++i) {
        int v = arr[i] != 0;
        arr[i] = v;
        cou += v;
    }
    return cou;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_and_count(int *arr, int N)
{
    if (N <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    int vlmax_i = (int)vlmax;

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    int vec_end = (vlmax_i > 0) ? (N - (N % vlmax_i)) : 0;
    for (; i < vec_end; i += vlmax_i) {
        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vlmax);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vx, 0, vlmax);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vone01 = __riscv_vadd_vx_i32m1_m(m, vzero, 1, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), vone01, vlmax);

        vacc = __riscv_vadd_vv_i32m1(vacc, vone01, vlmax);
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int cou = (int)__riscv_vmv_x_s_i32m1_i32(vsum);

    for (; i < N; ++i) {
        int v = arr[i] != 0;
        arr[i] = v;
        cou += v;
    }

    return cou;
}
