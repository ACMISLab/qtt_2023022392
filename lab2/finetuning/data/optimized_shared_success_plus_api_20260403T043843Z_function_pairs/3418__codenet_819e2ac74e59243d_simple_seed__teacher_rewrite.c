/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3418
 * Dataset record id: teacher::codenet_819e2ac74e59243d_simple_seed::grounded_direct_v1
 * sample_id: codenet_819e2ac74e59243d_simple_seed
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
int getStart(int h, int w, const char *stage, char c, int *row, int *col) {
    int i;
    int n = h * w;
    *row = -1;
    *col = -1;
    for (i = 0; i < n; ++i) {
        if (stage[i] == c) {
            *row = i / w;
            *col = i % w;
            return 1;
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int getStart(int h, int w, const char *stage, char c, int *row, int *col)
{
    int n = h * w;
    *row = -1;
    *col = -1;

    if (n <= 0) {
        return 0;
    }

    const uint8_t target = (uint8_t)c;
    size_t idx = 0;
    const size_t nbytes = (size_t)n;

    while (idx < nbytes) {
        size_t vl = __riscv_vsetvl_e8m8(nbytes - idx);
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)stage + idx, vl);
        vbool1_t m = __riscv_vmseq_vx_u8m8_b1(v, target, vl);
        ptrdiff_t pos = __riscv_vfirst_m_b1(m, vl);

        if (pos >= 0) {
            int found = (int)(idx + (size_t)pos);
            int r = found / w;
            *row = r;
            *col = found - r * w;
            return 1;
        }

        idx += vl;
    }

    return 0;
}
