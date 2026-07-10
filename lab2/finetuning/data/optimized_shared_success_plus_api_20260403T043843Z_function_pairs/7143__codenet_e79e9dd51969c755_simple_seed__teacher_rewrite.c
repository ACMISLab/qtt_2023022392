/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7143
 * Dataset record id: teacher::codenet_e79e9dd51969c755_simple_seed::grounded_direct_v1
 * sample_id: codenet_e79e9dd51969c755_simple_seed
 * split: val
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
int sorted_reverse_diff(char *s, int n) {
    int i, j;
    int a = 0, b = 0;
    for (i = 1; i < n; ++i) {
        char key = s[i];
        j = i - 1;
        while (j >= 0 && s[j] > key) {
            s[j + 1] = s[j];
            --j;
        }
        s[j + 1] = key;
    }
    for (i = 0; i < n; ++i) {
        a = a * 10 + (s[i] - '0');
        b = b * 10 + (s[n - 1 - i] - '0');
    }
    return b - a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sorted_reverse_diff(char *s, int n)
{
    int i, j;
    int a = 0, b = 0;

    if (n <= 0) return 0;

    int32_t tmp[n];
    for (i = 0; i < n; ++i) {
        tmp[i] = (int32_t)(signed char)s[i];
    }

    for (i = 1; i < n; ++i) {
        int32_t key = tmp[i];
        j = i - 1;
        while (j >= 0 && tmp[j] > key) {
            --j;
        }
        int pos = j + 1;
        if (pos != i) {
            int idx = i - 1;
            while (idx >= pos) {
                size_t avl = (size_t)(idx - pos + 1);
                size_t vl = __riscv_vsetvl_e32m8(avl);
                int start = idx - (int)vl + 1;
                vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(tmp + start), vl);
                __riscv_vse32_v_i32m8((int32_t *)(tmp + start + 1), v, vl);
                idx = start - 1;
            }
            tmp[pos] = key;
        }
    }

    for (i = 0; i < n; ++i) {
        s[i] = (char)tmp[i];
    }

    for (i = 0; i < n; ++i) {
        a = a * 10 + ((int)tmp[i] - '0');
        b = b * 10 + ((int)tmp[n - 1 - i] - '0');
    }
    return b - a;
}
