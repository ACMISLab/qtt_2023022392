/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1559
 * Dataset record id: teacher::codenet_37ac14450d269c8f_simple_seed::grounded_direct_v1
 * sample_id: codenet_37ac14450d269c8f_simple_seed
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
int find_matching_bracket_index(const char *s, int n, char c) {
    char d = (c == '(') ? ')' : ']';
    int lv = 1;
    int l = -1;
    for (int i = 1; i < n; ++i) {
        lv += (s[i] == c);
        lv -= (s[i] == d);
        if (l < 0 && lv == 0) {
            l = i;
        }
    }
    return l;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_matching_bracket_index(const char *s, int n, char c)
{
    char d = (c == '(') ? ')' : ']';
    int lv = 1;
    int i = 1;

    while (i < n) {
        size_t remaining = (size_t)(n - i);
        size_t vl = __riscv_vsetvl_e8m1(remaining);

        vint8m1_t vch = __riscv_vle8_v_i8m1((const int8_t *)(s + i), vl);
        vbool8_t m_open = __riscv_vmseq_vx_i8m1_b8(vch, (int8_t)c, vl);
        vbool8_t m_close = __riscv_vmseq_vx_i8m1_b8(vch, (int8_t)d, vl);

        vint8m1_t vdelta8 = __riscv_vmv_v_x_i8m1(0, vl);
        vdelta8 = __riscv_vadd_vx_i8m1_m(m_open, vdelta8, 1, vl);
        vdelta8 = __riscv_vsub_vx_i8m1_m(m_close, vdelta8, 1, vl);

        vint32m4_t vdelta = __riscv_vsext_vf4_i32m4(vdelta8, vl);

        vint32m4_t prefix = vdelta;
        vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m4_t shifted = __riscv_vslideup_vx_i32m4(vzero, prefix, offset, vl);
            prefix = __riscv_vadd_vv_i32m4(prefix, shifted, vl);
        }

        vint32m4_t vlevel = __riscv_vadd_vx_i32m4(prefix, lv, vl);
        vbool8_t m_zero = __riscv_vmseq_vx_i32m4_b8(vlevel, 0, vl);
        long found = __riscv_vfirst_m_b8(m_zero, vl);
        if (found >= 0) {
            return i + (int)found;
        }

        vint32m4_t vlast = __riscv_vslidedown_vx_i32m4(prefix, vl - 1, vl);
        int32_t chunk_sum = __riscv_vmv_x_s_i32m4_i32(vlast);
        lv += (int)chunk_sum;
        i += (int)vl;
    }

    return -1;
}
