/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6216
 * Dataset record id: teacher::codenet_ae6179e0c0abaed0_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ae6179e0c0abaed0_simple_seed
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
int find_cheese_steps(const char *town, int h, int w, int sx, int sy, char target) {
    int x = sx;
    int y = sy;
    int steps = 0;
    int ok = (x >= 0 && x < h && y >= 0 && y < w);
    while (ok && town[x * w + y] != target) {
        if (y + 1 < w && town[x * w + y + 1] != 'X') {
            y++;
        } else if (x + 1 < h && town[(x + 1) * w + y] != 'X') {
            x++;
        } else {
            ok = 0;
        }
        steps++;
    }
    return ok && town[x * w + y] == target ? steps : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_cheese_steps(const char *town, int h, int w, int sx, int sy, char target)
{
    int x = sx;
    int y = sy;
    int steps = 0;

    int ok = (x >= 0 && x < h && y >= 0 && y < w);
    if (!ok) return -1;

    for (;;) {
        const int idx = x * w + y;
        if (town[idx] == target) return steps;

        if (y + 1 < w && town[idx + 1] != 'X') {
            const uint8_t *p = (const uint8_t *)(const void *)(town + idx + 1);
            int remaining = w - (y + 1);

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t v = __riscv_vle8_v_u8m1(p, vl);

                vbool8_t m_x = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'X', vl);
                vbool8_t m_t = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)target, vl);
                vbool8_t m_stop = __riscv_vmor_mm_b8(m_x, m_t, vl);

                long first = __riscv_vfirst_m_b8(m_stop, vl);
                if (first < 0) {
                    y += (int)vl;
                    steps += (int)vl;
                    p += vl;
                    remaining -= (int)vl;
                    continue;
                }

                int off = (int)first;
                uint8_t c = p[off];
                if (c == (uint8_t)target) {
                    y += off + 1;
                    steps += off + 1;
                    return steps;
                }

                y += off;
                steps += off;
                break;
            }

            continue;
        }

        if (x + 1 < h && town[(x + 1) * w + y] != 'X') {
            x += 1;
            steps += 1;
            continue;
        }

        steps += 1;
        return -1;
    }
}
