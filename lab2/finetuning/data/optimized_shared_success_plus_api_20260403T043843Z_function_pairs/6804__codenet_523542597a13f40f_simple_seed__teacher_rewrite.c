/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6804
 * Dataset record id: teacher::codenet_523542597a13f40f_simple_seed::grounded_direct_v1
 * sample_id: codenet_523542597a13f40f_simple_seed
 * split: val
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
void init(_Bool *restrict array, int n) {
    for (int i = 0; i < n; ++i) {
        array[i] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(_Bool *restrict array, int n)
{
    if (n <= 0) return;

    unsigned char *p = (unsigned char *)(void *)array;
    size_t i = 0;
    size_t nn = (size_t)n;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e8m8(nn - i);
        vuint8m8_t vone = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8(p + i, vone, vl);
        i += vl;
    }
}
