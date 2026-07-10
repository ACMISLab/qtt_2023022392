/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6219
 * Dataset record id: teacher::codenet_affa68fb580d4404_simple_seed::whitelist_strict_v1
 * sample_id: codenet_affa68fb580d4404_simple_seed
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
void find_digit_position(const char *field, int H, int W, int n, int *gx, int *gy) {
    int x = -1;
    int y = -1;
    char target = (char)(n + '0');
    int total = H * W;

    for (int idx = 0; idx < total; ++idx) {
        if (field[idx] == target) {
            y = idx / W;
            x = idx % W;
        }
    }

    *gx = x;
    *gy = y;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find_digit_position(const char *field, int H, int W, int n, int *gx, int *gy)
{
    int x = -1;
    int y = -1;
    char target = (char)(n + '0');
    int total = H * W;

    if (total <= 0) {
        *gx = -1;
        *gy = -1;
        return;
    }

    const unsigned char *p = (const unsigned char *)field;
    int idx = total;

    while (idx > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)idx);
        idx -= (int)vl;

        vuint8m1_t v = __riscv_vle8_v_u8m1(p + (size_t)idx, vl);
        vbool8_t m_eq = __riscv_vmseq_vx_u8m1_b8(v, (unsigned char)target, vl);

        long first = __riscv_vfirst_m_b8(m_eq, vl);
        if (first >= 0) {
            for (int k = (int)vl - 1; k >= 0; --k) {
                int pos = idx + k;
                if ((char)p[(size_t)pos] == target) {
                    y = pos / W;
                    x = pos % W;
                    *gx = x;
                    *gy = y;
                    return;
                }
            }
        }
    }

    *gx = -1;
    *gy = -1;
}
