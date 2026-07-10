/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4954
 * Dataset record id: teacher::codenet_c1c36bcd7235b139_simple_seed::grounded_direct_v1
 * sample_id: codenet_c1c36bcd7235b139_simple_seed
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
char henkan(char *c, int i, const char *a, const char *b, int n) {
    for (int j = 0; j < n; j++) {
        if (c[i] == a[j]) {
            c[i] = b[j];
            break;
        }
    }
    return c[i];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char henkan(char *c, int i, const char *a, const char *b, int n)
{
    char t = c[i];

    for (int j = 0; j < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - j));
        vint8m1_t va = __riscv_vle8_v_i8m1((const int8_t *)(a + j), vl);
        vbool8_t m = __riscv_vmseq_vx_i8m1_b8(va, (int8_t)t, vl);
        long idx = __riscv_vfirst_m_b8(m, vl);
        if (idx >= 0) {
            c[i] = b[j + (int)idx];
            return c[i];
        }
        j += (int)vl;
    }

    return c[i];
}
