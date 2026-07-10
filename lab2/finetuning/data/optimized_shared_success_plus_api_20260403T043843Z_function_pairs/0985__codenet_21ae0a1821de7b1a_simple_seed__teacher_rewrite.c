/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0985
 * Dataset record id: teacher::codenet_21ae0a1821de7b1a_simple_seed::grounded_direct_v1
 * sample_id: codenet_21ae0a1821de7b1a_simple_seed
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
void mark_and_finalize_primes(int M, int j_begin, int j_step, _Bool *restrict found, _Bool *restrict isPrime) {
    for (int j = j_begin; j < M; j += j_step) {
        found[j] = 1;
    }
    for (int i = 2; i < M; ++i) {
        isPrime[i] = !found[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_and_finalize_primes(int M, int j_begin, int j_step, _Bool *restrict found, _Bool *restrict isPrime)
{
    if (j_step > 0) {
        for (int j = j_begin; j < M; ) {
            size_t max_elems = (size_t)((M - 1 - j) / j_step + 1);
            size_t vl = __riscv_vsetvl_e8m1(max_elems);
            vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)(found + j), (ptrdiff_t)j_step, vone, vl);
            j += (int)vl * j_step;
        }
    } else {
        for (int j = j_begin; j < M; j += j_step) {
            found[j] = 1;
        }
    }

    for (int i = 2; i < M; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(M - i));
        vuint8m1_t vf = __riscv_vle8_v_u8m1((const uint8_t *)(found + i), vl);
        vuint8m1_t vout = __riscv_vxor_vx_u8m1(vf, 1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(isPrime + i), vout, vl);
        i += (int)vl;
    }
}
