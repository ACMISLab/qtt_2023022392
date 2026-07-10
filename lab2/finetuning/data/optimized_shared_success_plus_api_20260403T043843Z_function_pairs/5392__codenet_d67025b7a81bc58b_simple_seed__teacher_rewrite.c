/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5392
 * Dataset record id: teacher::codenet_d67025b7a81bc58b_simple_seed::grounded_direct_v1
 * sample_id: codenet_d67025b7a81bc58b_simple_seed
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
int simple_seed(const char *restrict S, int len, int *restrict i, char c, int *restrict id_out) {
    int p = 0;

    if (c != '0') {
        while (*i < len && c == S[(*i)++]) {
            p++;
        }
        *id_out = c - '0';
    }

    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *restrict S, int len, int *restrict i, char c, int *restrict id_out)
{
    int p = 0;

    if (c != '0') {
        int cur = *i;
        const int8_t cc = (int8_t)c;

        while (cur < len) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(len - cur));
            vint8m1_t vs = __riscv_vle8_v_i8m1((const int8_t *)(S + cur), vl);
            vbool8_t mmis = __riscv_vmsne_vx_i8m1_b8(vs, cc, vl);
            long first = __riscv_vfirst_m_b8(mmis, vl);

            if (first < 0) {
                p += (int)vl;
                cur += (int)vl;
                continue;
            }

            p += (int)first;
            cur += (int)first + 1;
            break;
        }

        *i = cur;
        *id_out = (int)c - (int)'0';
    }

    return p;
}
