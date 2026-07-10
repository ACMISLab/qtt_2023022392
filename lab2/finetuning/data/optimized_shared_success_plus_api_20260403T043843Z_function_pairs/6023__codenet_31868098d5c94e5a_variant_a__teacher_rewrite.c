/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6023
 * Dataset record id: teacher::codenet_31868098d5c94e5a_variant_a::whitelist_strict_v1
 * sample_id: codenet_31868098d5c94e5a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
char* reverse(char *A){
    if (A == 0) {
        return A;
    }
    int left = 0;
    int right = 0;
    while (*(A + right) != '\0') {
        right++;
    }
    right--;
    while (left < right) {
        char tmp = *(A + left);
        *(A + left) = *(A + right);
        *(A + right) = tmp;
        left++;
        right--;
    }
    return A;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * reverse(char *A)
{
    if (A == 0) {
        return A;
    }

    char *end = A;
    while (*end != '\0') {
        end++;
    }
    if (end == A) {
        return A;
    }

    char *l = A;
    char *r = end - 1;

    while (l < r) {
        size_t pairs = (size_t)(r - l + 1) >> 1;
        if (pairs == 0) {
            break;
        }

        size_t vl = __riscv_vsetvl_e8m1(pairs);
        vuint8m1_t idx = __riscv_vid_v_u8m1(vl);
        idx = __riscv_vrsub_vx_u8m1(idx, (uint8_t)(vl - 1), vl);

        const uint8_t *pl = (const uint8_t *)l;
        uint8_t *pr = (uint8_t *)(r + 1 - (ptrdiff_t)vl);

        vuint8m1_t vL = __riscv_vle8_v_u8m1(pl, vl);
        vuint8m1_t vR = __riscv_vle8_v_u8m1(pr, vl);

        vuint8m1_t vL_rev = __riscv_vrgather_vv_u8m1(vL, idx, vl);
        vuint8m1_t vR_rev = __riscv_vrgather_vv_u8m1(vR, idx, vl);

        __riscv_vse8_v_u8m1((uint8_t *)l, vR_rev, vl);
        __riscv_vse8_v_u8m1(pr, vL_rev, vl);

        l += (ptrdiff_t)vl;
        r -= (ptrdiff_t)vl;
    }

    return A;
}
