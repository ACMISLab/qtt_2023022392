/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6311
 * Dataset record id: teacher::codenet_2edbb7849905cc8b_simple_seed::skeleton_first_v1
 * sample_id: codenet_2edbb7849905cc8b_simple_seed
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
void putArray(int digit[4], const char *str, const char mcxi[4]) {
    for (int i = 0; i < 4; ++i) {
        int pos = -1;
        for (int j = 0; str[j] != '\0'; ++j) {
            if (pos < 0 && str[j] == mcxi[i]) {
                pos = j;
            }
        }
        digit[i] = 0;
        if (pos >= 0) {
            int prev_is_digit = pos > 0 && str[pos - 1] >= '0' && str[pos - 1] <= '9';
            digit[i] = prev_is_digit ? (str[pos - 1] - '0') : 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void putArray(int digit[4], const char *str, const char mcxi[4])
{
    int len = 0;
    while (str[len] != '\0') {
        ++len;
    }

    for (int i = 0; i < 4; ++i) {
        int pos = -1;
        unsigned char target = (unsigned char)mcxi[i];

        for (int j = 0; j < len;) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(len - j));
            vuint8m1_t vs =
                __riscv_vle8_v_u8m1((const uint8_t *)(str + j), vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vs, target, vl);
            long first = __riscv_vfirst_m_b8(m, vl);
            if (first >= 0) {
                pos = j + (int)first;
                break;
            }
            j += (int)vl;
        }

        digit[i] = 0;
        if (pos >= 0) {
            int prev_is_digit =
                pos > 0 && str[pos - 1] >= '0' && str[pos - 1] <= '9';
            digit[i] = prev_is_digit ? (str[pos - 1] - '0') : 1;
        }
    }
}
