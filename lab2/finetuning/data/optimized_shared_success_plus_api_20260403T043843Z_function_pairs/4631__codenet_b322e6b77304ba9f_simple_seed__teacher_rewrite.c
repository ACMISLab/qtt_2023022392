/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4631
 * Dataset record id: teacher::codenet_b322e6b77304ba9f_simple_seed::grounded_direct_v1
 * sample_id: codenet_b322e6b77304ba9f_simple_seed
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
int encode(int t, char *out) {
    int len = 0;
    int i;

    for (i = 0; i < 4; ++i) {
        int d = t % 10;
        if (d > 0) out[len++] = "ixcm"[i];
        if (d > 1) out[len++] = (char)('0' + d);
        t /= 10;
    }

    for (i = 0; i < len / 2; ++i) {
        char tmp = out[i];
        out[i] = out[len - 1 - i];
        out[len - 1 - i] = tmp;
    }

    out[len] = '\0';
    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int encode(int t, char *out)
{
    int digits[4];
    int tmp_t = t;
    for (int i = 0; i < 4; ++i) {
        digits[i] = tmp_t % 10;
        tmp_t /= 10;
    }

    char buf[9];
    int len = 0;
    for (int i = 3; i >= 0; --i) {
        int d = digits[i];
        if (d > 1) {
            buf[len++] = (char)('0' + d);
            buf[len++] = "ixcm"[i];
        } else if (d == 1) {
            buf[len++] = "ixcm"[i];
        }
    }
    buf[len] = '\0';

    size_t total = (size_t)len + 1u;
    for (size_t pos = 0; pos < total; ) {
        size_t vl = __riscv_vsetvl_e8m1(total - pos);
        vuint8m1_t v = __riscv_vle8_v_u8m1((const unsigned char *)(buf + pos), vl);
        __riscv_vse8_v_u8m1((unsigned char *)(out + pos), v, vl);
        pos += vl;
    }

    return len;
}
