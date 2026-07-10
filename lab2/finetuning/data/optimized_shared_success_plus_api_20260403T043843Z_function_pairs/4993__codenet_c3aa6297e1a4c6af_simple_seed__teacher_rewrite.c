/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4993
 * Dataset record id: teacher::codenet_c3aa6297e1a4c6af_simple_seed::grounded_direct_v1
 * sample_id: codenet_c3aa6297e1a4c6af_simple_seed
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
void simple_seed(const int *restrict a, int l, int *restrict maxn, int *restrict minn) {
    int t = 1;
    *maxn = 0;
    *minn = 0;
    for (int i = 0; i < l - 1; ++i) {
        t *= 10;
    }
    for (int i = 0; i < l; ++i) {
        *maxn += a[i] * t;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const int *restrict a, int l, int *restrict maxn, int *restrict minn)
{
    int t = 1;
    *maxn = 0;
    *minn = 0;

    for (int i = 0; i < l - 1; ++i) {
        t *= 10;
    }

    if (l <= 0) {
        return;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)l);
    int vlmax_i = (int)vlmax;

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int i = 0;
    int vec_end = l - (l % vlmax_i);
    for (; i < vec_end; i += vlmax_i) {
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, va, vlmax);
    }

    int sum_tail = 0;
    for (; i < l; ++i) {
        sum_tail += a[i];
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t sum_vec = 0;
    __riscv_vse32_v_i32m1(&sum_vec, vred, 1);

    long long total = (long long)sum_vec + (long long)sum_tail;
    *maxn = (int)(total * (long long)t);
}
