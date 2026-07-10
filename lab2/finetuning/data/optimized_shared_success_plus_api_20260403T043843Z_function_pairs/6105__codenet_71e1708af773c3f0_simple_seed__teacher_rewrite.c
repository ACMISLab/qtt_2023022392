/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6105
 * Dataset record id: teacher::codenet_71e1708af773c3f0_simple_seed::whitelist_strict_v1
 * sample_id: codenet_71e1708af773c3f0_simple_seed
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
void simple_seed(int n, int c, unsigned char *osenbei, void (*step)(int)) {
    int i;
    if (n--) {
        step(n);
        for (i = 0; i < c; i++) {
            osenbei[n * c + i] ^= 1u;
        }
        step(n);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int n, int c, unsigned char *osenbei, void (*step)(int)) {
    if (n--) {
        step(n);

        if (c > 0) {
            unsigned char *p = osenbei + n * c;
            for (int i = 0; i < c; ) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)(c - i));
                vuint8m8_t v = __riscv_vle8_v_u8m8(p + i, vl);
                v = __riscv_vxor_vx_u8m8(v, 1u, vl);
                __riscv_vse8_v_u8m8(p + i, v, vl);
                i += (int)vl;
            }
        }

        step(n);
    }
}
