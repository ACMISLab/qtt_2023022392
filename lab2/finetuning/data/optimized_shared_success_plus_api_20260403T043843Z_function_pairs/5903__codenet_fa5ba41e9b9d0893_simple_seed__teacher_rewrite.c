/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5903
 * Dataset record id: teacher::codenet_fa5ba41e9b9d0893_simple_seed::grounded_direct_v1
 * sample_id: codenet_fa5ba41e9b9d0893_simple_seed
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
void firstcheck(const char *field, int W, int H, int *sx, int *sy) {
    for (int idx = 0; idx < W * H; ++idx) {
        if (field[idx] == 'S') {
            *sx = idx / H;
            *sy = idx % H;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void firstcheck(const char *field, int W, int H, int *sx, int *sy)
{
    int n = W * H;
    if (n <= 0)
        return;

    int last = -1;
    int idx = n - 1;
    while (idx >= 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(idx + 1));
        vuint8m1_t v = __riscv_vlse8_v_u8m1((const uint8_t *)(field + idx), (ptrdiff_t)-1, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'S', vl);
        long pos = __riscv_vfirst_m_b8(m, vl);
        if (pos >= 0) {
            last = idx - (int)pos;
            break;
        }
        idx -= (int)vl;
    }

    if (last >= 0) {
        *sx = last / H;
        *sy = last % H;
    }
}
