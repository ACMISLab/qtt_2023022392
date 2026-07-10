/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3250
 * Dataset record id: teacher::codenet_7af83320db3c3424_simple_seed::grounded_direct_v1
 * sample_id: codenet_7af83320db3c3424_simple_seed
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
int checkAndDelete(int x, int y, int w, int *restrict t) {
    int base = y * w;
    int tx = x;
    int value = t[base + x];

    while (tx < w && t[base + tx] == value) {
        ++tx;
    }

    int len = tx - x;
    if (len < 3) {
        return 0;
    }

    for (int i = x; i < tx; ++i) {
        t[base + i] = 0;
    }

    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int checkAndDelete(int x, int y, int w, int *restrict t)
{
    int base = y * w;
    int *p = t + base + x;
    int value = *p;

    int remaining = w - x;
    int len = 0;
    while (len < remaining) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(remaining - len));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(p + len), vl);
        vbool4_t m_eq = __riscv_vmseq_vx_i32m8_b4(v, value, vl);
        vbool4_t m_neq = __riscv_vmnot_m_b4(m_eq, vl);
        long first = __riscv_vfirst_m_b4(m_neq, vl);
        if (first >= 0) {
            len += (int)first;
            break;
        }
        len += (int)vl;
    }

    if (len < 3) {
        return 0;
    }

    for (int i = 0; i < len;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(len - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(p + i), vz, vl);
        i += (int)vl;
    }

    return len;
}
