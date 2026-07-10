/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1478
 * Dataset record id: teacher::codenet_352dddfd903c3347_simple_seed::grounded_direct_v1
 * sample_id: codenet_352dddfd903c3347_simple_seed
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
int simple_seed(int input, const int digit[8], const char suu[8], char out[3]) {
    int n = 0;
    if (input >= 1) {
        if (input > 1) {
            for (int t = 0; t < 8; ++t) {
                if (digit[t] == input) {
                    out[n++] = suu[t];
                    break;
                }
            }
        }
        out[n++] = 'i';
    }
    out[n] = '\0';
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int input, const int digit[8], const char suu[8], char out[3])
{
    int n = 0;
    if (input >= 1) {
        if (input > 1) {
            int idx = -1;
            for (int i = 0; i < 8 && idx < 0;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - i));
                vint32m1_t vdig = __riscv_vle32_v_i32m1((const int32_t *)(digit + i), vl);
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vdig, (int32_t)input, vl);
                long first = __riscv_vfirst_m_b32(meq, vl);
                if (first >= 0) {
                    idx = i + (int)first;
                    break;
                }
                i += (int)vl;
            }
            if (idx >= 0) {
                out[n++] = suu[idx];
            }
        }
        out[n++] = 'i';
    }
    out[n] = '\0';
    return n;
}
