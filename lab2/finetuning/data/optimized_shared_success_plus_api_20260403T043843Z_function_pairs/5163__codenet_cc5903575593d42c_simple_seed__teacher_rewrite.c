/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5163
 * Dataset record id: teacher::codenet_cc5903575593d42c_simple_seed::grounded_direct_v1
 * sample_id: codenet_cc5903575593d42c_simple_seed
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
int simple_seed(const char *x, const char *chr, const int *num) {
    int res = 0, n = 1;
    for (int i = 0; x[i] != '\0'; ++i) {
        int j;
        for (j = 0; j < 4; ++j) {
            if (x[i] == chr[j]) {
                res += n * num[j];
                n = 1;
                j = 10;
            }
        }
        if (j < 10) {
            n = x[i] - '0';
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *x, const char *chr, const int *num)
{
    int res = 0;
    int n = 1;

    const size_t vl = __riscv_vsetvl_e8m1(4);
    const vuint8m1_t v_chr = __riscv_vle8_v_u8m1((const uint8_t *)chr, vl);

    for (int i = 0; x[i] != '\0'; ++i) {
        const char c = x[i];
        const vuint8m1_t v_c = __riscv_vmv_v_x_u8m1((uint8_t)c, vl);
        const vbool8_t m = __riscv_vmseq_vv_u8m1_b8(v_chr, v_c, vl);
        const long match_index = __riscv_vfirst_m_b8(m, vl);

        if (match_index >= 0) {
            res += n * num[match_index];
            n = 1;
        } else {
            n = (int)(c - '0');
        }
    }

    return res;
}
