/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5687
 * Dataset record id: teacher::codenet_e7b4706ccf7ec926_simple_seed::grounded_direct_v1
 * sample_id: codenet_e7b4706ccf7ec926_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int bfs(int s, int e, const char *pos, int H, int W) {
    int sx = -1, sy = -1, ex = -1, ey = -1;
    int total = H * W;
    for (int idx = 0; idx < total; ++idx) {
        int v = pos[idx] - '0';
        if (v == s) {
            sx = idx / W;
            sy = idx % W;
        } else if (v == e) {
            ex = idx / W;
            ey = idx % W;
        }
    }
    if (sx < 0 || ex < 0) {
        return -1;
    }
    {
        int dx = sx - ex;
        int dy = sy - ey;
        dx = (dx < 0) ? -dx : dx;
        dy = (dy < 0) ? -dy : dy;
        return dx + dy;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int s, int e, const char *pos, int H, int W)
{
    int total = H * W;
    if (s == e) return -1;

    int s_idx = -1;
    int e_idx = -1;

    if (total > 0) {
        const uint8_t *p = (const uint8_t *)(const void *)pos;
        const uint8_t cs = (uint8_t)('0' + s);
        const uint8_t ce = (uint8_t)('0' + e);
        ptrdiff_t neg_stride = (ptrdiff_t)-1;

        size_t off = (size_t)total;
        while (off && (s_idx < 0 || e_idx < 0)) {
            size_t vl = __riscv_vsetvl_e8m1(off);
            const uint8_t *base = p + (off - 1);
            vuint8m1_t vch = __riscv_vlse8_v_u8m1(base, neg_stride, vl);

            if (s_idx < 0) {
                vbool8_t ms = __riscv_vmseq_vx_u8m1_b8(vch, cs, vl);
                long first = __riscv_vfirst_m_b8(ms, vl);
                if (first >= 0) {
                    s_idx = (int)(off - 1 - (size_t)first);
                }
            }

            if (e_idx < 0) {
                vbool8_t me = __riscv_vmseq_vx_u8m1_b8(vch, ce, vl);
                long first = __riscv_vfirst_m_b8(me, vl);
                if (first >= 0) {
                    e_idx = (int)(off - 1 - (size_t)first);
                }
            }

            off -= vl;
        }
    }

    if (s_idx < 0 || e_idx < 0) return -1;

    int sx = s_idx / W;
    int sy = s_idx - sx * W;
    int ex = e_idx / W;
    int ey = e_idx - ex * W;

    int dx = sx - ex;
    int dy = sy - ey;
    dx = (dx < 0) ? -dx : dx;
    dy = (dy < 0) ? -dy : dy;
    return dx + dy;
}
