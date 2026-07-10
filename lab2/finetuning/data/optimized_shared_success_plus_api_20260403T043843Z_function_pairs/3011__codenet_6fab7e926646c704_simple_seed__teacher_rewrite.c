/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3011
 * Dataset record id: teacher::codenet_6fab7e926646c704_simple_seed::grounded_direct_v1
 * sample_id: codenet_6fab7e926646c704_simple_seed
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
void mark_composites(int M, int *prime) {
    int i, j;
    for (i = 0; i < M && i < 2; ++i) {
        prime[i] = 0;
    }
    for (i = 2; i < M; ++i) {
        int keep = prime[i] != 0;
        for (j = i + i; j < M; j += i) {
            int v = prime[j];
            prime[j] = v * (1 - keep);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int M, int *prime)
{
    int i, j;
    for (i = 0; i < M && i < 2; ++i) {
        prime[i] = 0;
    }
    for (i = 2; i < M; ++i) {
        int keep = prime[i] != 0;
        if (!keep) {
            continue;
        }
        ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
        j = i + i;
        while (j < M) {
            int rem = (M - 1 - j) / i + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(prime + j), byte_stride, vz, vl);
            j += (int)vl * i;
        }
    }
}
