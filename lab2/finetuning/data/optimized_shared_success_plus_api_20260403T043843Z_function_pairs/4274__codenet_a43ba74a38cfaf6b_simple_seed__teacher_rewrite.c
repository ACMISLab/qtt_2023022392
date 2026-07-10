/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4274
 * Dataset record id: teacher::codenet_a43ba74a38cfaf6b_simple_seed::grounded_direct_v1
 * sample_id: codenet_a43ba74a38cfaf6b_simple_seed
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
void split_digits_padded(long x, int *b, long L) {
    long i = 0;
    while (i < L) {
        long extracting = x >= 10;
        long digit = extracting ? (x % 10) : x;
        b[i] = (int)digit;
        x = extracting ? (x / 10) : 0;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split_digits_padded(long x, int *b, long L)
{
    long i = 0;
    while (i < L && x != 0) {
        long extracting = x >= 10;
        long digit = extracting ? (x % 10) : x;
        b[i] = (int)digit;
        x = extracting ? (x / 10) : 0;
        ++i;
    }

    while (i < L) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(L - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(b + i, vzero, vl);
        i += (long)vl;
    }
}
