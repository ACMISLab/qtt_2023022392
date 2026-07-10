/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1012
 * Dataset record id: teacher::codenet_239bcc82bb526dcc_simple_seed::grounded_direct_v1
 * sample_id: codenet_239bcc82bb526dcc_simple_seed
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
void copy(char *restrict x, const char *restrict t, int l) {
    for (int i = 0; i < l + 1; ++i) {
        x[i] = t[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy(char *restrict x, const char *restrict t, int l)
{
    if (l < 0) {
        return;
    }

    size_t n = (size_t)l + 1u;
    size_t i = 0;

    const unsigned char *src = (const unsigned char *)t;
    unsigned char *dst = (unsigned char *)x;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8(n - i);
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(src + i), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(dst + i), v, vl);
        i += vl;
    }
}
