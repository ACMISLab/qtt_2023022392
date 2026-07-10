/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5692
 * Dataset record id: teacher::codenet_e7ea52d1caa5c4bf_simple_seed::grounded_direct_v1
 * sample_id: codenet_e7ea52d1caa5c4bf_simple_seed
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
int format_with_units(int n, const char *unit[4], char *out) {
    int pos = 0;
    for (int i = 1000, idx = 3; i >= 1; i /= 10, --idx) {
        int d = n / i;
        if (d != 0) {
            if (d > 1) {
                out[pos++] = (char)('0' + d);
            }
            const char *u = unit[idx];
            while (*u != '\0') {
                out[pos++] = *u++;
            }
        }
        n %= i;
    }
    out[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int format_with_units(int n, const char *unit[4], char *out)
{
    int pos = 0;

    for (int i = 1000, idx = 3; i >= 1; i /= 10, --idx) {
        int d = n / i;
        if (d != 0) {
            if (d > 1) {
                out[pos++] = (char)('0' + d);
            }

            const char *u = unit[idx];
            size_t len = __builtin_strlen(u);
            size_t copied = 0;
            while (copied < len) {
                size_t vl = __riscv_vsetvl_e8m1(len - copied);
                vuint8m1_t v =
                    __riscv_vle8_v_u8m1((const uint8_t *)(const void *)(u + copied), vl);
                __riscv_vse8_v_u8m1((uint8_t *)(void *)(out + pos + (int)copied), v, vl);
                copied += vl;
            }
            pos += (int)len;
        }
        n %= i;
    }

    out[pos] = '\0';
    return pos;
}
