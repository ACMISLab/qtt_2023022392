/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7249
 * Dataset record id: teacher::codenet_28dc10f4d1f35500_simple_seed::grounded_direct_v1
 * sample_id: codenet_28dc10f4d1f35500_simple_seed
 * split: test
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
void simple_seed(unsigned int in, int L, char *restrict out)
{
    int len = 0;
    while (in != 0U) {
        out[len] = (char)('0' + (in % 10U));
        ++len;
        in /= 10U;
    }
    while (len != L) {
        out[len] = '0';
        ++len;
    }
    out[len] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(unsigned int in, int L, char *restrict out)
{
    int len = 0;
    while (in != 0U) {
        out[len] = (char)('0' + (in % 10U));
        ++len;
        in /= 10U;
    }

    if (len < L) {
        size_t remaining = (size_t)(L - len);
        uint8_t *p = (uint8_t *)out + (size_t)len;
        size_t off = 0;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)'0', vl);
            __riscv_vse8_v_u8m8(p + off, vz, vl);
            off += vl;
            remaining -= vl;
        }
        len = L;
    }
    out[len] = '\0';
}
