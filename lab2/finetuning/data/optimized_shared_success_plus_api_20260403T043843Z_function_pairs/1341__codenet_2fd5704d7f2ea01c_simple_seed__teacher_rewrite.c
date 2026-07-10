/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1341
 * Dataset record id: teacher::codenet_2fd5704d7f2ea01c_simple_seed::grounded_direct_v1
 * sample_id: codenet_2fd5704d7f2ea01c_simple_seed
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
int isPalindrome(int l, int r, const char *restrict s) {
    int ok = 1;
    while (l < r) {
        ok &= (s[l] == s[r]);
        ++l;
        --r;
    }
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isPalindrome(int l, int r, const char *restrict s)
{
    if (l >= r) {
        return 1;
    }

    int pairs = (r - l + 1) >> 1;
    if (pairs <= 0) {
        return 1;
    }

    size_t vl = __riscv_vsetvl_e8m1((size_t)pairs);
    vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
    vbool8_t mismatch = __riscv_vmsne_vv_u8m1_b8(vzero, vzero, vl);

    const uint8_t *s8 = (const uint8_t *)s;
    int i = 0;
    while (i + (int)vl <= pairs) {
        vuint8m1_t vleft = __riscv_vle8_v_u8m1(s8 + l + i, vl);
        vuint8m1_t vright = __riscv_vlse8_v_u8m1(s8 + r - i, (ptrdiff_t)-1, vl);
        vbool8_t neq = __riscv_vmsne_vv_u8m1_b8(vleft, vright, vl);
        mismatch = __riscv_vmor_mm_b8(mismatch, neq, vl);
        i += (int)vl;
    }

    if (__riscv_vcpop_m_b8(mismatch, vl) != 0) {
        return 0;
    }

    while (i < pairs) {
        if (s[l + i] != s[r - i]) {
            return 0;
        }
        ++i;
    }

    return 1;
}
