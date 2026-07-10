/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3582
 * Dataset record id: teacher::codenet_894893f28f2f923c_simple_seed::grounded_direct_v1
 * sample_id: codenet_894893f28f2f923c_simple_seed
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
void locate_positions(int h, int w, const char g[h + 1][w + 1], int pos_row[10], int pos_col[10]) {
    for (int i = 1; i <= h; ++i) {
        for (int j = 1; j <= w; ++j) {
            char c = g[i][j];
            if (c == 'S') {
                pos_row[0] = i;
                pos_col[0] = j;
            }
            if (c >= '0' && c <= '9') {
                int d = c - '0';
                pos_row[d] = i;
                pos_col[d] = j;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void locate_positions(int h, int w, const char g[h + 1][w + 1], int pos_row[10], int pos_col[10])
{
    if (h <= 0 || w <= 0) {
        return;
    }

    unsigned int seen = 0;
    const unsigned int all_seen = (1u << 10) - 1u;

    for (int i = h; i >= 1; --i) {
        int j = w;
        while (j >= 1 && seen != all_seen) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)j);
            const int j_end = j;

            vuint8m1_t bytes = __riscv_vlse8_v_u8m1((const uint8_t *)&g[i][j_end], -1, vl);

            if ((seen & (1u << 0)) == 0) {
                vbool8_t mS = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'S', vl);
                vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'0', vl);
                vbool8_t m = __riscv_vmor_mm_b8(mS, m0, vl);
                long idx = __riscv_vfirst_m_b8(m, vl);
                if (idx >= 0) {
                    pos_row[0] = i;
                    pos_col[0] = j_end - (int)idx;
                    seen |= (1u << 0);
                    if (seen == all_seen) {
                        return;
                    }
                }
            }

            if ((seen & (1u << 1)) == 0) {
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'1', vl);
                long idx = __riscv_vfirst_m_b8(m, vl);
                if (idx >= 0) {
                    pos_row[1] = i;
                    pos_col[1] = j_end - (int)idx;
                    seen |= (1u << 1);
                    if (seen == all_seen) {
                        return;
                    }
                }
            }

            if ((seen & (1u << 2)) == 0) {
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'2', vl);
                long idx = __riscv_vfirst_m_b8(m, vl);
                if (idx >= 0) {
                    pos_row[2] = i;
                    pos_col[2] = j_end - (int)idx;
                    seen |= (1u << 2);
                    if (seen == all_seen) {
                        return;
                    }
                }
            }

            if ((seen & (1u << 3)) == 0) {
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'3', vl);
                long idx = __riscv_vfirst_m_b8(m, vl);
                if (idx >= 0) {
                    pos_row[3] = i;
                    pos_col[3] = j_end - (int)idx;
                    seen |= (1u << 3);
                    if (seen == all_seen) {
                        return;
                    }
                }
            }

            if ((seen & (1u << 4)) == 0) {
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'4', vl);
                long idx = __riscv_vfirst_m_b8(m, vl);
                if (idx >= 0) {
                    pos_row[4] = i;
                    pos_col[4] = j_end - (int)idx;
                    seen |= (1u << 4);
                    if (seen == all_seen) {
                        return;
                    }
                }
            }

            if ((seen & (1u << 5)) == 0) {
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'5', vl);
                long idx = __riscv_vfirst_m_b8(m, vl);
                if (idx >= 0) {
                    pos_row[5] = i;
                    pos_col[5] = j_end - (int)idx;
                    seen |= (1u << 5);
                    if (seen == all_seen) {
                        return;
                    }
                }
            }

            if ((seen & (1u << 6)) == 0) {
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'6', vl);
                long idx = __riscv_vfirst_m_b8(m, vl);
                if (idx >= 0) {
                    pos_row[6] = i;
                    pos_col[6] = j_end - (int)idx;
                    seen |= (1u << 6);
                    if (seen == all_seen) {
                        return;
                    }
                }
            }

            if ((seen & (1u << 7)) == 0) {
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'7', vl);
                long idx = __riscv_vfirst_m_b8(m, vl);
                if (idx >= 0) {
                    pos_row[7] = i;
                    pos_col[7] = j_end - (int)idx;
                    seen |= (1u << 7);
                    if (seen == all_seen) {
                        return;
                    }
                }
            }

            if ((seen & (1u << 8)) == 0) {
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'8', vl);
                long idx = __riscv_vfirst_m_b8(m, vl);
                if (idx >= 0) {
                    pos_row[8] = i;
                    pos_col[8] = j_end - (int)idx;
                    seen |= (1u << 8);
                    if (seen == all_seen) {
                        return;
                    }
                }
            }

            if ((seen & (1u << 9)) == 0) {
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(bytes, (uint8_t)'9', vl);
                long idx = __riscv_vfirst_m_b8(m, vl);
                if (idx >= 0) {
                    pos_row[9] = i;
                    pos_col[9] = j_end - (int)idx;
                    seen |= (1u << 9);
                    if (seen == all_seen) {
                        return;
                    }
                }
            }

            j -= (int)vl;
        }

        if (seen == all_seen) {
            return;
        }
    }
}
