/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1063
 * Dataset record id: teacher::codenet_2599ba442aa72cda_simple_seed::grounded_direct_v1
 * sample_id: codenet_2599ba442aa72cda_simple_seed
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
void fill_res_simple(const char *str, char *res, int n, int pos, int check) {
    int use_reverse = (check == 1 || check == 2);
    for (int i = pos + 1; i < n; ++i) {
        int src = use_reverse ? (n - (i - pos)) : i;
        res[i] = str[src];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_res_simple(const char *str, char *res, int n, int pos, int check) {
    int use_reverse = (check == 1 || check == 2);
    int start = pos + 1;
    if (start >= n) {
        return;
    }

    const char *src_start = str + start;
    const char *src_end = str + n;
    char *dst_start = res + start;
    char *dst_end = res + n;

    uintptr_t s0 = (uintptr_t)src_start;
    uintptr_t s1 = (uintptr_t)src_end;
    uintptr_t d0 = (uintptr_t)dst_start;
    uintptr_t d1 = (uintptr_t)dst_end;

    int overlap = (d0 < s1) && (s0 < d1);
    if (overlap) {
        for (int i = start; i < n; ++i) {
            int src = use_reverse ? (n - (i - pos)) : i;
            res[i] = str[src];
        }
        return;
    }

    if (!use_reverse) {
        for (int i = start; i < n; ) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
            vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(str + i), vl);
            __riscv_vse8_v_u8m8((uint8_t *)(res + i), v, vl);
            i += (int)vl;
        }
        return;
    }

    uint8_t *dp = (uint8_t *)(res + start);
    const uint8_t *sp = (const uint8_t *)(str + (n - 1));
    int remaining = n - start;
    ptrdiff_t stride = (ptrdiff_t)-1;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
        vuint8m8_t v = __riscv_vlse8_v_u8m8(sp, stride, vl);
        __riscv_vse8_v_u8m8(dp, v, vl);

        dp += vl;
        sp -= vl;
        remaining -= (int)vl;
    }
}
