/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4945
 * Dataset record id: teacher::codenet_c166bcb1accd2ded_simple_seed::grounded_direct_v1
 * sample_id: codenet_c166bcb1accd2ded_simple_seed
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
char *build_mcxi(int t, const char *mcxi, char *sa) {
    int a;
    int i;
    int j;
    int len = 0;

    sa[0] = '\0';
    for (i = 0; t > 0; ++i, t /= 10) {
        a = t % 10;
        if (a > 0) {
            if (a > 1) {
                for (j = len; j > 0; --j) {
                    sa[j + 1] = sa[j - 1];
                }
                sa[0] = (char)('0' + a);
                sa[1] = mcxi[i];
                len += 2;
            } else {
                for (j = len; j > 0; --j) {
                    sa[j] = sa[j - 1];
                }
                sa[0] = mcxi[i];
                len += 1;
            }
            sa[len] = '\0';
        }
    }
    return sa;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *build_mcxi(int t, const char *mcxi, char *sa)
{
    sa[0] = '\0';
    if (t <= 0) {
        return sa;
    }

    int digits[10];
    int nd = 0;
    int tmp_t = t;
    while (tmp_t > 0 && nd < 10) {
        digits[nd++] = tmp_t % 10;
        tmp_t /= 10;
    }

    char tmp[32];
    int out = 0;
    for (int pos = nd - 1; pos >= 0; --pos) {
        int a = digits[pos];
        if (a > 0) {
            if (a > 1) {
                tmp[out++] = (char)('0' + a);
                tmp[out++] = mcxi[pos];
            } else {
                tmp[out++] = mcxi[pos];
            }
        }
    }
    tmp[out] = '\0';

    size_t total = (size_t)out + 1;
    size_t off = 0;
    while (off < total) {
        size_t vl = __riscv_vsetvl_e8m1(total - off);
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(tmp + off), vl);
        __riscv_vse8_v_u8m1((uint8_t *)(sa + off), v, vl);
        off += vl;
    }

    return sa;
}
