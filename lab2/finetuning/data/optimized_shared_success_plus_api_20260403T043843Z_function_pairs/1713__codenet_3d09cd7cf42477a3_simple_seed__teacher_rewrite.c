/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1713
 * Dataset record id: teacher::codenet_3d09cd7cf42477a3_simple_seed::grounded_direct_v1
 * sample_id: codenet_3d09cd7cf42477a3_simple_seed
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
void compute_exclusive_sums(const int *A, int N, int a, const int *B, int M, int *out) {
    int totalA = 0;
    int totalB = 0;
    for (int i = 0; i < N; ++i) {
        totalA += A[i];
    }
    for (int i = 0; i < M; ++i) {
        totalB += B[i];
    }
    int sumAExcludingA = totalA - A[a];
    for (int b = 0; b < M; ++b) {
        out[b] = sumAExcludingA + (totalB - B[b]);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_exclusive_sums(const int *A, int N, int a, const int *B, int M, int *out)
{
    const int32_t *A32 = (const int32_t *)A;
    const int32_t *B32 = (const int32_t *)B;
    int32_t *out32 = (int32_t *)out;

    int32_t totalA = 0;
    int32_t totalB = 0;

    if (N > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)N);
        size_t vec_elems = ((size_t)N / vlmax) * vlmax;
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (size_t i = 0; i < vec_elems; i += vlmax) {
            vint32m1_t va = __riscv_vle32_v_i32m1(A32 + i, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, va, vlmax);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        totalA = (int32_t)__riscv_vmv_x_s_i32m1_i32(vred);

        for (size_t i = vec_elems; i < (size_t)N; ++i) {
            totalA += A32[i];
        }
    }

    if (M > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)M);
        size_t vec_elems = ((size_t)M / vlmax) * vlmax;
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (size_t i = 0; i < vec_elems; i += vlmax) {
            vint32m1_t vb = __riscv_vle32_v_i32m1(B32 + i, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vb, vlmax);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        totalB = (int32_t)__riscv_vmv_x_s_i32m1_i32(vred);

        for (size_t i = vec_elems; i < (size_t)M; ++i) {
            totalB += B32[i];
        }
    }

    int32_t sumAExcludingA = totalA - A32[a];
    int32_t base = sumAExcludingA + totalB;

    for (int b = 0; b < M; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(M - b));
        vint32m1_t vB = __riscv_vle32_v_i32m1(B32 + b, vl);
        vint32m1_t vNegB = __riscv_vmul_vx_i32m1(vB, (int32_t)-1, vl);
        vint32m1_t vOut = __riscv_vadd_vx_i32m1(vNegB, base, vl);
        __riscv_vse32_v_i32m1(out32 + b, vOut, vl);
        b += (int)vl;
    }
}
