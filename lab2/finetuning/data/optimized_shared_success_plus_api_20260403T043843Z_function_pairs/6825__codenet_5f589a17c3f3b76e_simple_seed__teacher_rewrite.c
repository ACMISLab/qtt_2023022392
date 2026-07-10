/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6825
 * Dataset record id: teacher::codenet_5f589a17c3f3b76e_simple_seed::grounded_direct_v1
 * sample_id: codenet_5f589a17c3f3b76e_simple_seed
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
int insert_sorted_unique(int *n, unsigned int *sz, unsigned int cap, int a) {
    unsigned int i = 0;
    while (i < *sz && n[i] < a) {
        i++;
    }
    if (i < *sz && n[i] == a) {
        return 0;
    }
    if (*sz >= cap) {
        return -1;
    }
    unsigned int j = *sz;
    while (j > i) {
        n[j] = n[j - 1];
        j--;
    }
    n[i] = a;
    (*sz)++;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int insert_sorted_unique(int *n, unsigned int *sz, unsigned int cap, int a)
{
    unsigned int i = 0;
    unsigned int cur = *sz;

    while (i < cur && n[i] < a) {
        i++;
    }
    if (i < cur && n[i] == a) {
        return 0;
    }
    if (cur >= cap) {
        return -1;
    }

    unsigned int rem = cur - i;
    while (rem != 0) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)rem);
        unsigned int start = (i + rem) - (unsigned int)vl;
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(n + start), vl);
        __riscv_vse32_v_i32m8((int32_t *)(n + start + 1), v, vl);
        rem -= (unsigned int)vl;
    }

    n[i] = a;
    *sz = cur + 1;
    return 1;
}
