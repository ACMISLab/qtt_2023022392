/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5840
 * Dataset record id: teacher::codenet_f50256a3e000233e_simple_seed::grounded_direct_v1
 * sample_id: codenet_f50256a3e000233e_simple_seed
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
void find1(int g, int W, int H, char map1[W][H], int *sx, int *sy) {
    for (int i = 0; i < W; ++i) {
        for (int k = 0; k < H; ++k) {
            if (map1[i][k] == 'S' || map1[i][k] == (char)(g + '0')) {
                if (map1[i][k] == 'S') {
                    map1[i][k] = '.';
                }
                *sx = i;
                *sy = k;
                return;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find1(int g, int W, int H, char map1[W][H], int *sx, int *sy)
{
    const uint8_t s_val = (uint8_t)'S';
    const uint8_t d_val = (uint8_t)(unsigned char)(g + '0');

    for (int i = 0; i < W; ++i) {
        uint8_t *row = (uint8_t *)map1[i];
        int k = 0;
        while (k < H) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(H - k));

            vuint8m1_t v = __riscv_vle8_v_u8m1(row + k, vl);
            vbool8_t m_s = __riscv_vmseq_vx_u8m1_b8(v, s_val, vl);
            vbool8_t m_d = __riscv_vmseq_vx_u8m1_b8(v, d_val, vl);

            long idx_s = __riscv_vfirst_m_b8(m_s, vl);
            long idx_d = __riscv_vfirst_m_b8(m_d, vl);
            if (idx_s >= 0 || idx_d >= 0) {
                long idx;
                if (idx_s < 0) {
                    idx = idx_d;
                } else if (idx_d < 0) {
                    idx = idx_s;
                } else {
                    idx = (idx_s < idx_d) ? idx_s : idx_d;
                }

                int kk = k + (int)idx;
                char c = map1[i][kk];
                if (c == 'S') {
                    map1[i][kk] = '.';
                }
                *sx = i;
                *sy = kk;
                return;
            }

            k += (int)vl;
        }
    }
}
