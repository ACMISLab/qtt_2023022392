/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0839
 * Dataset record id: teacher::codenet_13572170042ce3e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_13572170042ce3e5_simple_seed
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
void initialize_isP_k(int N, _Bool *isP, int *k) {
    for (int i = 0; i < N; ++i) {
        isP[i] = 1;
    }
    if (N > 0) {
        isP[0] = 0;
        k[0] = 0;
    }
    if (N > 1) {
        isP[1] = 0;
        k[1] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void initialize_isP_k(int N, _Bool *isP, int *k)
{
    if (N <= 0) {
        return;
    }

    uint8_t *p = (uint8_t *)(void *)isP;
    int i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(N - i));
        vuint8m8_t v = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8(p + i, v, vl);
        i += (int)vl;
    }

    isP[0] = 0;
    k[0] = 0;
    if (N > 1) {
        isP[1] = 0;
        k[1] = 0;
    }
}
