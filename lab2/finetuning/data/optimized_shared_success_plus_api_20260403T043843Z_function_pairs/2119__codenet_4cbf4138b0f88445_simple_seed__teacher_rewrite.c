/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2119
 * Dataset record id: teacher::codenet_4cbf4138b0f88445_simple_seed::grounded_direct_v1
 * sample_id: codenet_4cbf4138b0f88445_simple_seed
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
void firstcheck(const char *field, int w, int h, int *sx, int *sy) {
    int total = w * h;
    for (int idx = 0; idx < total; ++idx) {
        if (field[idx] == 'S') {
            *sx = idx / h;
            *sy = idx % h;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void firstcheck(const char *field, int w, int h, int *sx, int *sy)
{
    int total = w * h;
    if (total <= 0) {
        return;
    }

    const unsigned char *base = (const unsigned char *)field;
    size_t remaining = (size_t)total;
    const unsigned char target = (unsigned char)'S';

    const unsigned char *end = base + remaining;
    while (remaining != 0) {
        size_t vl = __riscv_vsetvl_e8m1(remaining);
        end -= vl;

        vuint8m1_t v = __riscv_vle8_v_u8m1(end, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, target, vl);

        long any = __riscv_vfirst_m_b8(m, vl);
        if (any >= 0) {
            size_t nbytes = (vl + 7u) >> 3;
            unsigned char bits[nbytes];

            __riscv_vsm_v_b8(bits, m, vl);

            size_t b = nbytes - 1u;
            unsigned char last = bits[b];
            unsigned char valid_mask =
                (unsigned char)((1u << (((vl - 1u) & 7u) + 1u)) - 1u);
            last = (unsigned char)(last & valid_mask);
            while (last == 0) {
                if (b == 0) {
                    break;
                }
                --b;
                last = bits[b];
            }

            if (last != 0) {
                unsigned int x = (unsigned int)last;
                int bit = 31 - __builtin_clz(x);
                size_t pos = b * 8u + (size_t)bit;
                size_t abs_idx = (size_t)(end - base) + pos;
                int cur = (int)abs_idx;
                *sx = cur / h;
                *sy = cur % h;
                return;
            }
        }

        remaining -= vl;
    }
}
