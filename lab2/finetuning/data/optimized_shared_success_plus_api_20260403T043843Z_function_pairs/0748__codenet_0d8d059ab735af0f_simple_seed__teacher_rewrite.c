/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0748
 * Dataset record id: teacher::codenet_0d8d059ab735af0f_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d8d059ab735af0f_simple_seed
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
int simple_seed(const char *restrict s, int *restrict i, char c, int t) {
    int c2 = 0;
    int idx = *i;
    do {
        ++idx;
        ++c2;
    } while (s[idx] == c);
    if (s[idx] == '0' && '2' <= c && c <= '6') {
        t += 'a' + ((c - '2') * 3) + ((c2 - 1) % 3);
    }
    *i = idx;
    return t;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *restrict s, int *restrict i, char c, int t)
{
    const int idx0 = *i;
    int pos = idx0 + 1;

    const size_t vlmax = __riscv_vsetvlmax_e8m1();
    const uint8_t uc = (uint8_t)c;

    int idx;
    for (;;) {
        size_t vl = __riscv_vsetvl_e8m1(vlmax);
        vuint8m1_t vs = __riscv_vle8_v_u8m1((const uint8_t *)(s + pos), vl);
        vbool8_t meq = __riscv_vmseq_vx_u8m1_b8(vs, uc, vl);
        vbool8_t mne = __riscv_vmnot_m_b8(meq, vl);
        long off = __riscv_vfirst_m_b8(mne, vl);
        if (off >= 0) {
            idx = pos + (int)off;
            break;
        }
        pos += (int)vl;
    }

    const int c2 = idx - idx0;

    if (s[idx] == '0' && '2' <= c && c <= '6') {
        t += 'a' + ((c - '2') * 3) + ((c2 - 1) % 3);
    }

    *i = idx;
    return t;
}
