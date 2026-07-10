/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6103
 * Dataset record id: teacher::codenet_71a8db29704e4102_simple_seed::whitelist_strict_v1
 * sample_id: codenet_71a8db29704e4102_simple_seed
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
int search(int i, char c, char *str, int l) {
    char d;
    char e;
    if (c == '(') {
        d = ')';
        e = ']';
    } else if (c == '[') {
        d = ']';
        e = ')';
    } else {
        return 0;
    }
    str[i] = '0';
    int found = 0;
    int result = 0;
    for (int j = i + 1; j < l && found == 0; ++j) {
        char v = str[j];
        if (v == d) {
            str[j] = '0';
            result = 1;
            found = 1;
        } else if (v == e) {
            str[j] = '0';
            result = 0;
            found = 1;
        }
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(int i, char c, char *str, int l)
{
    char d;
    char e;
    if (c == '(') {
        d = ')';
        e = ']';
    } else if (c == '[') {
        d = ']';
        e = ')';
    } else {
        return 0;
    }

    str[i] = '0';
    const uint8_t ud = (uint8_t)d;
    const uint8_t ue = (uint8_t)e;

    for (int j = i + 1; j < l; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(l - j));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(str + j), vl);

        vbool8_t md = __riscv_vmseq_vx_u8m1_b8(v, ud, vl);
        vbool8_t me = __riscv_vmseq_vx_u8m1_b8(v, ue, vl);
        vbool8_t m = __riscv_vmor_mm_b8(md, me, vl);

        long idx = __riscv_vfirst_m_b8(m, vl);
        if (idx >= 0) {
            int pos = j + (int)idx;
            char ch = str[pos];
            str[pos] = '0';
            return (ch == d) ? 1 : 0;
        }

        j += (int)vl;
    }

    return 0;
}
