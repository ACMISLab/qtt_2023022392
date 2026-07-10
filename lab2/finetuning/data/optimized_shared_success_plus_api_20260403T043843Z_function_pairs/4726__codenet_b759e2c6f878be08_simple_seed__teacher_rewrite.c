/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4726
 * Dataset record id: teacher::codenet_b759e2c6f878be08_simple_seed::grounded_direct_v1
 * sample_id: codenet_b759e2c6f878be08_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void shuffle(const int *cards, int *out, int p, int c) {
    int n = p + c - 1;
    for (int i = 0; i < n; ++i) {
        if (i < c) {
            out[i] = cards[p - 1 + i];
        } else {
            out[i] = cards[i - c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shuffle(const int *cards, int *out, int p, int c)
{
    int n = p + c - 1;
    if (n <= 0) return;

    const int32_t *cards32 = (const int32_t *)cards;
    int32_t *out32 = (int32_t *)out;

    if (c <= 0) {
        const int32_t *src = cards32 - c;
        int remaining = n;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
            vint32m8_t v = __riscv_vle32_v_i32m8(src, vl);
            __riscv_vse32_v_i32m8(out32, v, vl);
            src += vl;
            out32 += vl;
            remaining -= (int)vl;
        }
        return;
    }

    if (c >= n) {
        const int32_t *src = cards32 + (p - 1);
        int remaining = n;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
            vint32m8_t v = __riscv_vle32_v_i32m8(src, vl);
            __riscv_vse32_v_i32m8(out32, v, vl);
            src += vl;
            out32 += vl;
            remaining -= (int)vl;
        }
        return;
    }

    {
        const int32_t *src0 = cards32 + (p - 1);
        int remaining = c;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
            vint32m8_t v = __riscv_vle32_v_i32m8(src0, vl);
            __riscv_vse32_v_i32m8(out32, v, vl);
            src0 += vl;
            out32 += vl;
            remaining -= (int)vl;
        }
    }

    {
        const int32_t *src1 = cards32;
        int32_t *dst1 = out32;
        int remaining = n - c;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
            vint32m8_t v = __riscv_vle32_v_i32m8(src1, vl);
            __riscv_vse32_v_i32m8(dst1, v, vl);
            src1 += vl;
            dst1 += vl;
            remaining -= (int)vl;
        }
    }
}
