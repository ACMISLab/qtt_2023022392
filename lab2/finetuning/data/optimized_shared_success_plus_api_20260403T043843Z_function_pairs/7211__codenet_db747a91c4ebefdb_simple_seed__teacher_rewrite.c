/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7211
 * Dataset record id: teacher::codenet_db747a91c4ebefdb_simple_seed::skeleton_first_v1
 * sample_id: codenet_db747a91c4ebefdb_simple_seed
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
int sort_chars_and_atoi(char *restrict c, int L)
{
    extern int atoi(const char *);
    for (int i = 0; i < L - 1; ++i) {
        for (int j = i + 1; j < L; ++j) {
            char ci = c[i];
            char cj = c[j];
            int swap = ci > cj;
            c[i] = swap ? cj : ci;
            c[j] = swap ? ci : cj;
        }
    }
    return atoi(c);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sort_chars_and_atoi(char *restrict c, int L)
{
    extern int atoi(const char *);
    if (L <= 1) {
        return atoi(c);
    }

    for (int i = 0; i < L - 1; ++i) {
        int remaining = L - i;
        signed char minv = (signed char)c[i];

        int off = 0;
        while (off < remaining) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(remaining - off));
            vint8m1_t v = __riscv_vle8_v_i8m1((const int8_t *)(c + i + off), vl);
            vint8m1_t seed = __riscv_vmv_v_x_i8m1((int8_t)minv, vl);
            vint8m1_t red = __riscv_vredmin_vs_i8m1_i8m1(v, seed, vl);
            minv = (signed char)__riscv_vmv_x_s_i8m1_i8(red);
            off += (int)vl;
        }

        int minpos = i;
        off = 0;
        while (off < remaining) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(remaining - off));
            vint8m1_t v = __riscv_vle8_v_i8m1((const int8_t *)(c + i + off), vl);
            vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, (int8_t)minv, vl);
            long pos = __riscv_vfirst_m_b8(m, vl);
            if (pos >= 0) {
                minpos = i + off + (int)pos;
                break;
            }
            off += (int)vl;
        }

        if (minpos != i) {
            char t = c[i];
            c[i] = c[minpos];
            c[minpos] = t;
        }
    }

    return atoi(c);
}
