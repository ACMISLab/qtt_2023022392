/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4629
 * Dataset record id: teacher::codenet_b3147819b97dbaca_simple_seed::grounded_direct_v1
 * sample_id: codenet_b3147819b97dbaca_simple_seed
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
char *bitset_to_string(const int *v, int n, char *res) {
    for (int i = 0; i < n; ++i) {
        res[i] = (char)('0' + (v[i] & 1));
    }
    res[n] = '\0';
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *bitset_to_string(const int *v, int n, char *res)
{
    if (n <= 0) {
        res[0] = '\0';
        return res;
    }

    const uint8_t *vin8 = (const uint8_t *)(const void *)v;
    uint8_t *out8 = (uint8_t *)(void *)res;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t vbytes =
            __riscv_vlse8_v_u8m8(vin8 + (size_t)i * (size_t)sizeof(int),
                                 (ptrdiff_t)sizeof(int), vl);
        vuint8m8_t vbits = __riscv_vand_vx_u8m8(vbytes, 1, vl);
        vuint8m8_t vchars = __riscv_vadd_vx_u8m8(vbits, (uint8_t)'0', vl);
        __riscv_vse8_v_u8m8(out8 + i, vchars, vl);

        i += (int)vl;
    }

    res[n] = '\0';
    return res;
}
