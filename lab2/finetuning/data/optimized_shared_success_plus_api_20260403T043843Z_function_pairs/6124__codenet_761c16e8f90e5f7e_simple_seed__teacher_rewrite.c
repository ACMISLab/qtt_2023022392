/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6124
 * Dataset record id: teacher::codenet_761c16e8f90e5f7e_simple_seed::whitelist_strict_v1
 * sample_id: codenet_761c16e8f90e5f7e_simple_seed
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
int excluded_sum_delta(const int *A, int N, const int *B, int M, int a, int b) {
    int s1 = 0;
    int s2 = 0;
    for (int i = 0; i < N; ++i) {
        s1 += (i != a) ? A[i] : 0;
    }
    for (int i = 0; i < M; ++i) {
        s2 += (i != b) ? B[i] : 0;
    }
    s1 += (b >= 0 && b < M) ? B[b] : 0;
    return s1 - s2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int excluded_sum_delta(const int *A, int N, const int *B, int M, int a, int b)
{
    int sumA = 0;
    int sumB = 0;

    if (N > 0) {
        const int32_t *p = (const int32_t *)A;
        size_t remaining = (size_t)N;

        size_t vlmax = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            p += vl;
            remaining -= vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        sumA = (int)__riscv_vmv_x_s_i32m1_i32(vres);
    }

    if (M > 0) {
        const int32_t *p = (const int32_t *)B;
        size_t remaining = (size_t)M;

        size_t vlmax = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            p += vl;
            remaining -= vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        sumB = (int)__riscv_vmv_x_s_i32m1_i32(vres);
    }

    if (a >= 0 && a < N) {
        sumA -= A[a];
    }
    if (b >= 0 && b < M) {
        int bb = B[b];
        sumB -= bb;
        sumA += bb;
    }

    return sumA - sumB;
}
