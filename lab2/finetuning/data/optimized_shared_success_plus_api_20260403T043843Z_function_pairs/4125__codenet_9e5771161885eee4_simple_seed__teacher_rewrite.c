/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4125
 * Dataset record id: teacher::codenet_9e5771161885eee4_simple_seed::grounded_direct_v1
 * sample_id: codenet_9e5771161885eee4_simple_seed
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
int find_and_mark_step(char *fac, const int *fo, int len, int ab, int *tot) {
    int i = 0;
    while (i < len) {
        if (fac[i] != 'X' && fac[i] - '0' == ab) {
            *tot += fo[i];
            fac[i] = '.';
            return ab + 1;
        }
        ++i;
    }
    return ab;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_and_mark_step(char *fac, const int *fo, int len, int ab, int *tot)
{
    if (len <= 0) {
        return ab;
    }

    unsigned char target = (unsigned char)(ab + (int)'0');
    if (target == (unsigned char)'X') {
        return ab;
    }

    int i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(len - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(fac + i), vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, target, vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            int idx = i + (int)first;
            *tot += fo[idx];
            fac[idx] = '.';
            return ab + 1;
        }
        i += (int)vl;
    }

    return ab;
}
