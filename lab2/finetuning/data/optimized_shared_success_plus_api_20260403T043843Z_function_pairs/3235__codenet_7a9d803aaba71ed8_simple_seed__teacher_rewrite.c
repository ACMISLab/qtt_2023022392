/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3235
 * Dataset record id: teacher::codenet_7a9d803aaba71ed8_simple_seed::grounded_direct_v1
 * sample_id: codenet_7a9d803aaba71ed8_simple_seed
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
int check(int h, int w, const char *tile, int (*loopchk)(int, int, int)) {
    int posw = 114514;
    int posh = 114514;
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            if (tile[i * w + j] == '@') {
                posh = i;
                posw = j;
                break;
            }
        }
        if (posw != 114514) {
            break;
        }
    }
    return 1 + loopchk(posh, posw, 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(int h, int w, const char *tile, int (*loopchk)(int, int, int))
{
    int posw = 114514;
    int posh = 114514;

    if (h > 0 && w > 0) {
        const uint8_t target = (uint8_t)'@';

        for (int i = 0; i < h; ++i) {
            const uint8_t *row = (const uint8_t *)tile + (size_t)i * (size_t)w;

            size_t j = 0;
            while (j < (size_t)w) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)w - j);
                vuint8m8_t v = __riscv_vle8_v_u8m8(row + j, vl);
                vbool1_t m = __riscv_vmseq_vx_u8m8_b1(v, target, vl);
                long first = __riscv_vfirst_m_b1(m, vl);
                if (first >= 0) {
                    posh = i;
                    posw = (int)(j + (size_t)first);
                    goto found;
                }
                j += vl;
            }
        }
    }

found:
    return 1 + loopchk(posh, posw, 0);
}
