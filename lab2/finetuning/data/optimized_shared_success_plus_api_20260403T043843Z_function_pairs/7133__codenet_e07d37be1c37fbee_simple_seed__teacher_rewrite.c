/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7133
 * Dataset record id: teacher::codenet_e07d37be1c37fbee_simple_seed::grounded_direct_v1
 * sample_id: codenet_e07d37be1c37fbee_simple_seed
 * split: val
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
int enc(int x, const char ch[4], char *ans) {
    int xx = x;
    int len = 0;

    for (int i = 0; i < 4; ++i) {
        int now = xx % 10;
        xx /= 10;
        if (now == 0) {
            continue;
        }
        ans[len++] = ch[i];
        if (now == 1) {
            continue;
        }
        ans[len++] = (char)('0' + now);
    }

    for (int i = 0, j = len - 1; i < j; ++i, --j) {
        char t = ans[i];
        ans[i] = ans[j];
        ans[j] = t;
    }

    ans[len] = '\0';
    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int enc(int x, const char ch[4], char *ans)
{
    int xx = x;
    int len = 0;
    unsigned char tmp[8];

    for (int idx = 0; idx < 4; ++idx) {
        int now = xx % 10;
        xx /= 10;
        if (now == 0) {
            continue;
        }
        tmp[len++] = (unsigned char)ch[idx];
        if (now == 1) {
            continue;
        }
        tmp[len++] = (unsigned char)('0' + now);
    }

    for (int i = 0, j = len - 1; i < j; ++i, --j) {
        unsigned char t = tmp[i];
        tmp[i] = tmp[j];
        tmp[j] = t;
    }

    if (len > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)len);
        vuint8m1_t v = __riscv_vle8_v_u8m1(tmp, vl);
        __riscv_vse8_v_u8m1((unsigned char *)ans, v, vl);
    }
    ans[len] = '\0';
    return len;
}
