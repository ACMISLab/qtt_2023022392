/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2313
 * Dataset record id: teacher::codenet_53f5a78bdd947df9_variant_a::grounded_direct_v1
 * sample_id: codenet_53f5a78bdd947df9_variant_a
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
char *reverse_cstr(char *A) {
    char *save = A;
    int n = 0;
    for (; A[n] != '\0'; ++n) {
    }
    for (int i = 0; i < n / 2; ++i) {
        char t = A[i];
        A[i] = A[n - 1 - i];
        A[n - 1 - i] = t;
    }
    return save;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *reverse_cstr(char *A)
{
    char *save = A;
    int n = 0;
    while (A[n] != '\0') {
        ++n;
    }

    size_t half = (size_t)n / 2u;
    size_t i = 0;
    while (i < half) {
        size_t rem = half - i;
        size_t avl = rem < 255u ? rem : 255u;
        size_t vl = __riscv_vsetvl_e8m1(avl);

        char *left = A + (ptrdiff_t)i;
        char *right = A + (ptrdiff_t)n - (ptrdiff_t)i - (ptrdiff_t)vl;

        vuint8m1_t vleft = __riscv_vle8_v_u8m1((const uint8_t *)left, vl);
        vuint8m1_t vright = __riscv_vle8_v_u8m1((const uint8_t *)right, vl);

        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        vuint8m1_t rev = __riscv_vrsub_vx_u8m1(vid, (uint8_t)(vl - 1u), vl);

        vuint8m1_t vleft_rev = __riscv_vrgather_vv_u8m1(vleft, rev, vl);
        vuint8m1_t vright_rev = __riscv_vrgather_vv_u8m1(vright, rev, vl);

        __riscv_vse8_v_u8m1((uint8_t *)left, vright_rev, vl);
        __riscv_vse8_v_u8m1((uint8_t *)right, vleft_rev, vl);

        i += vl;
    }

    return save;
}
