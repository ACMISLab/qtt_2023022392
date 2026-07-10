/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0715
 * Dataset record id: teacher::codenet_0b10649138e34dc7_simple_seed::grounded_direct_v1
 * sample_id: codenet_0b10649138e34dc7_simple_seed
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
void eratos_mark(int N, int *restrict Eratos) {
    if (N > 0) Eratos[0] = 0;
    if (N > 1) Eratos[1] = 0;
    for (int i = 2; i * i <= N; ++i) {
        if (Eratos[i] == 1) {
            for (int j = 2; i * j < N; ++j) {
                Eratos[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos_mark(int N, int *restrict Eratos)
{
    if (N > 0) Eratos[0] = 0;
    if (N > 1) Eratos[1] = 0;

    for (int i = 2; i * i <= N; ++i) {
        if (Eratos[i] == 1) {
            int j = i + i;
            if (j >= N) {
                continue;
            }

            const ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (j < N) {
                size_t max_elems = (size_t)((N - j + i - 1) / i);
                size_t vl = __riscv_vsetvl_e32m1(max_elems);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(Eratos + j), byte_stride, vzero, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
