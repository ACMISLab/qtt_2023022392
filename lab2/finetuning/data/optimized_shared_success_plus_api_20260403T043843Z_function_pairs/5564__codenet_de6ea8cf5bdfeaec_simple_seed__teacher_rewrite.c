/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5564
 * Dataset record id: teacher::codenet_de6ea8cf5bdfeaec_simple_seed::grounded_direct_v1
 * sample_id: codenet_de6ea8cf5bdfeaec_simple_seed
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
void find_last_one(int W, int H, const char field[W][H], int *gx, int *gy) {
    *gx = -1;
    *gy = -1;
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < H; ++j) {
            if (field[i][j] == '1') {
                *gx = i;
                *gy = j;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find_last_one(int W, int H, const char field[W][H], int *gx, int *gy)
{
    *gx = -1;
    *gy = -1;
    if (W <= 0 || H <= 0) return;

    for (int i = W - 1; i >= 0; --i) {
        const int8_t *row = (const int8_t *)(const void *)field[i];
        int j_end = H;
        while (j_end > 0) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)j_end);
            const int8_t *base = row + (j_end - 1);
            vint8m1_t v = __riscv_vlse8_v_i8m1(base, -(ptrdiff_t)1, vl);
            vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, (int8_t)'1', vl);
            long idx = __riscv_vfirst_m_b8(m, vl);
            if (idx >= 0) {
                *gx = i;
                *gy = (j_end - 1) - (int)idx;
                return;
            }
            j_end -= (int)vl;
        }
    }
}
