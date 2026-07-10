/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4121
 * Dataset record id: teacher::codenet_9e42e9130c77c715_variant_a::grounded_direct_v1
 * sample_id: codenet_9e42e9130c77c715_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_retry_fission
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
unsigned int find_highest_nonzero_digit(const unsigned int *number, unsigned int max_digits) {
    unsigned int digits = max_digits;
    while (digits > 0 && number[digits] == 0U) {
        digits--;
    }
    return digits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int find_highest_nonzero_digit(const unsigned int *number, unsigned int max_digits)
{
    unsigned int digits = max_digits;
    while (digits > 0U) {
        size_t remaining = (size_t)digits + 1U;
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        size_t start = remaining - vl;

        vuint32m1_t v = __riscv_vlse32_v_u32m1(number + digits, -(ptrdiff_t)sizeof(*number), vl);
        vbool32_t nz = __riscv_vmsne_vx_u32m1_b32(v, 0U, vl);
        long first = __riscv_vfirst_m_b32(nz, vl);
        if (first >= 0) {
            return (unsigned int)((size_t)digits - (size_t)first);
        }

        if (start == 0U) {
            break;
        }
        digits = (unsigned int)(start - 1U);
    }

    return 0U;
}
