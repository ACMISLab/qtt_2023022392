/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4738
 * Dataset record id: teacher::codenet_b841bde0beb996d3_simple_seed::grounded_direct_v1
 * sample_id: codenet_b841bde0beb996d3_simple_seed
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
int NEXT(const char *src, int n, int L, char *out) {
    int i = 0;
    while (i < L) {
        out[i] = (i < n) ? src[i] : '0';
        ++i;
    }
    return L;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int NEXT(const char *src, int n, int L, char *out)
{
    if (L <= 0) return L;

    int n0 = (n > 0) ? n : 0;
    int copy_len = (n0 < L) ? n0 : L;

    if (copy_len > 0) {
        uintptr_t src_addr = (uintptr_t)(const void *)src;
        uintptr_t out_addr = (uintptr_t)(void *)out;

        if (out_addr > src_addr && out_addr < src_addr + (uintptr_t)copy_len) {
            for (int i = 0; i < copy_len; ++i) out[i] = src[i];
        } else {
            const uint8_t *src8 = (const uint8_t *)(const void *)src;
            uint8_t *out8 = (uint8_t *)(void *)out;

            size_t i = 0;
            size_t ncopy = (size_t)copy_len;
            while (i < ncopy) {
                size_t vl = __riscv_vsetvl_e8m8(ncopy - i);
                vuint8m8_t v = __riscv_vle8_v_u8m8(src8 + i, vl);
                __riscv_vse8_v_u8m8(out8 + i, v, vl);
                i += vl;
            }
        }
    }

    int fill_len = L - copy_len;
    if (fill_len > 0) {
        uint8_t *out8 = (uint8_t *)(void *)(out + copy_len);
        size_t i = 0;
        size_t nfill = (size_t)fill_len;
        while (i < nfill) {
            size_t vl = __riscv_vsetvl_e8m8(nfill - i);
            vuint8m8_t vfill = __riscv_vmv_v_x_u8m8((uint8_t)'0', vl);
            __riscv_vse8_v_u8m8(out8 + i, vfill, vl);
            i += vl;
        }
    }

    return L;
}
