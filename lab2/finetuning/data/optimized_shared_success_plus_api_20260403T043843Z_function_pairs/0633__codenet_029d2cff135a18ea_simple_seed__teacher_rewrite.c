/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0633
 * Dataset record id: teacher::codenet_029d2cff135a18ea_simple_seed::grounded_direct_v1
 * sample_id: codenet_029d2cff135a18ea_simple_seed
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
void fill_padded_digits(unsigned int a, int l, char *v) {
    int i = 0;
    while (i < l) {
        unsigned int has_digit = (a != 0u);
        unsigned int digit = a % 10u;
        v[i] = (char)('0' + (int)(digit * has_digit));
        a = (a / 10u) * has_digit;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_padded_digits(unsigned int a, int l, char *v)
{
    if (l <= 0) return;

    int i = 0;
    while (i < l) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(l - i));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0x30, vl);
        __riscv_vse8_v_u8m8((uint8_t *)v + i, vz, vl);
        i += (int)vl;
    }

    unsigned int x = a;
    for (int i = 0; i < l && x != 0u; ++i) {
        unsigned int digit = x % 10u;
        v[i] = (char)('0' + (int)digit);
        x /= 10u;
    }
}
