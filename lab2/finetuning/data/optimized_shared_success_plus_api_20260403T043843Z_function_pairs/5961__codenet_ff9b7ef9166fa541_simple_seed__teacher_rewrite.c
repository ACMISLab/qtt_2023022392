/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5961
 * Dataset record id: teacher::codenet_ff9b7ef9166fa541_simple_seed::grounded_direct_v1
 * sample_id: codenet_ff9b7ef9166fa541_simple_seed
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
char *replace_suffix_with_7(char *restrict a, int n, int pos9) {
    a[pos9] = '7';
    int pos = pos9 + 1;
    while (pos != n) {
        a[pos] = '7';
        pos++;
    }
    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * replace_suffix_with_7(char *restrict a, int n, int pos9)
{
    a[pos9] = '7';
    int pos = pos9 + 1;
    int remaining = n - pos;
    if (remaining <= 0) return a;

    while (remaining > 0 && (((unsigned long)(a + pos)) & 3ul) != 0ul) {
        a[pos++] = '7';
        remaining--;
    }

    int word_count = remaining >> 2;
    if (word_count > 0) {
        int32_t __attribute__((__may_alias__)) *p32 =
            (int32_t __attribute__((__may_alias__)) *)(a + pos);
        const int32_t pattern = (int32_t)0x37373737;

        while (word_count > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)word_count);
            vint32m1_t v = __riscv_vmv_v_x_i32m1(pattern, vl);
            __riscv_vse32_v_i32m1((int32_t *)p32, v, vl);
            p32 += (int)vl;
            word_count -= (int)vl;
        }

        pos += (remaining & ~3);
        remaining &= 3;
    }

    while (remaining > 0) {
        a[pos++] = '7';
        remaining--;
    }

    return a;
}
