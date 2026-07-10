/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3827
 * Dataset record id: teacher::codenet_92b612d9d0b944fc_simple_seed::grounded_direct_v1
 * sample_id: codenet_92b612d9d0b944fc_simple_seed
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
int solve(int h, int w, int n, const char map[h][w]) {
    if (h <= 0 || w <= 0) {
        return -1;
    }

    int result = -1;
    const char *data = &map[0][0];
    int total = h * w;

    for (int i = 0; i < total; ++i) {
        if (data[i] == 'S') {
            result = i;
            break;
        }
    }

    (void)n;
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int h, int w, int n, const char map[h][w])
{
    if (h <= 0 || w <= 0) {
        return -1;
    }

    const unsigned char *data = (const unsigned char *)&map[0][0];
    int total = h * w;

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(total - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8(data + i, vl);
        vbool1_t m = __riscv_vmseq_vx_u8m8_b1(v, (uint8_t)'S', vl);
        long first = __riscv_vfirst_m_b1(m, vl);
        if (first >= 0) {
            (void)n;
            return i + (int)first;
        }
        i += (int)vl;
    }

    (void)n;
    return -1;
}
