/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1003
 * Dataset record id: teacher::codenet_232b88000fcba19f_simple_seed::grounded_direct_v1
 * sample_id: codenet_232b88000fcba19f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int find_at_position(const char *tile, int h, int w, int *posh, int *posw) {
    int ph = 114514;
    int pw = 114514;
    for (int k = 0; k < h * w; ++k) {
        if (tile[k] == '@') {
            ph = k / w;
            pw = k % w;
            break;
        }
    }
    *posh = ph;
    *posw = pw;
    return pw != 114514;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_at_position(const char *tile, int h, int w, int *posh, int *posw)
{
    int ph = 114514;
    int pw = 114514;

    int n = h * w;
    if (n > 0) {
        int k = 0;
        while (k < n) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(n - k));
            vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(tile + k), vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'@', vl);
            long idx = __riscv_vfirst_m_b8(m, vl);
            if (idx >= 0) {
                int pos = k + (int)idx;
                ph = pos / w;
                pw = pos - ph * w;
                break;
            }
            k += (int)vl;
        }
    }

    *posh = ph;
    *posw = pw;
    return pw != 114514;
}
