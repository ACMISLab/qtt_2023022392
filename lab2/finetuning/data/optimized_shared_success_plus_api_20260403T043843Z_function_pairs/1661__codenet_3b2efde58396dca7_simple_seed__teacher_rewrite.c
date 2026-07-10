/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1661
 * Dataset record id: teacher::codenet_3b2efde58396dca7_simple_seed::grounded_direct_v1
 * sample_id: codenet_3b2efde58396dca7_simple_seed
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
void split_string(const char *restrict in, int n, char *restrict out1, char *restrict out2, int idx) {
    int o1 = 0;
    int o2 = 0;
    for (int i = 0; i < n; ++i) {
        if (i < idx) {
            out1[o1++] = in[i];
        } else {
            out2[o2++] = in[i];
        }
    }
    out1[o1] = '\0';
    out2[o2] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split_string(const char *restrict in, int n, char *restrict out1, char *restrict out2, int idx)
{
    if (n <= 0) {
        out1[0] = '\0';
        out2[0] = '\0';
        return;
    }

    int len1 = idx;
    if (len1 < 0) len1 = 0;
    if (len1 > n) len1 = n;
    int len2 = n - len1;

    for (int i = 0; i < len1; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(len1 - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(in + i), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(out1 + i), v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < len2; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(len2 - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(in + len1 + i), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(out2 + i), v, vl);
        i += (int)vl;
    }

    out1[len1] = '\0';
    out2[len2] = '\0';
}
