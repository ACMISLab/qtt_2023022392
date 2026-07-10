/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7130
 * Dataset record id: teacher::codenet_def586864259be14_simple_seed::grounded_direct_v1
 * sample_id: codenet_def586864259be14_simple_seed
 * split: val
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
void find_position(const char *board, int H, int W, int pos[10][3]) {
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            int c = board[i * W + j];

            if (c == 'S') {
                pos[0][0] = 0;
                pos[0][1] = i;
                pos[0][2] = j;
            }

            if (c >= '0' && c <= '9') {
                int k = c - '0';
                pos[k][0] = 0;
                pos[k][1] = i;
                pos[k][2] = j;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find_position(const char *board, int H, int W, int pos[10][3])
{
    if (H <= 0 || W <= 0) return;

    for (int i = 0; i < H; ++i) {
        const unsigned char *row =
            (const unsigned char *)board + (size_t)i * (size_t)W;

        int j = 0;
        while (j < W) {
            size_t avl = (size_t)(W - j);
            if (avl > 256u) avl = 256u;
            size_t vl = __riscv_vsetvl_e8m1(avl);

            vuint8m1_t v = __riscv_vle8_v_u8m1(row + j, vl);

            vbool8_t m_s = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'S', vl);
            vbool8_t m_ge0 = __riscv_vmsgeu_vx_u8m1_b8(v, (uint8_t)'0', vl);
            vbool8_t m_le9 = __riscv_vmsleu_vx_u8m1_b8(v, (uint8_t)'9', vl);
            vbool8_t m_digit = __riscv_vmand_mm_b8(m_ge0, m_le9, vl);
            vbool8_t m = __riscv_vmor_mm_b8(m_s, m_digit, vl);

            if (__riscv_vcpop_m_b8(m, vl) != 0) {
                vuint8m1_t vids = __riscv_vid_v_u8m1(vl);
                while (__riscv_vcpop_m_b8(m, vl) != 0) {
                    long idx = __riscv_vfirst_m_b8(m, vl);
                    vuint8m1_t vdown =
                        __riscv_vslidedown_vx_u8m1(v, (size_t)idx, vl);
                    uint8_t c = __riscv_vmv_x_s_u8m1_u8(vdown);
                    int col = j + (int)idx;

                    if (c == (uint8_t)'S') {
                        pos[0][0] = 0;
                        pos[0][1] = i;
                        pos[0][2] = col;
                    }
                    if (c >= (uint8_t)'0' && c <= (uint8_t)'9') {
                        int k = (int)(c - (uint8_t)'0');
                        pos[k][0] = 0;
                        pos[k][1] = i;
                        pos[k][2] = col;
                    }

                    vbool8_t m_eq =
                        __riscv_vmseq_vx_u8m1_b8(vids, (uint8_t)idx, vl);
                    vbool8_t m_neq = __riscv_vmnot_m_b8(m_eq, vl);
                    m = __riscv_vmand_mm_b8(m, m_neq, vl);
                }
            }

            j += (int)vl;
        }
    }
}
