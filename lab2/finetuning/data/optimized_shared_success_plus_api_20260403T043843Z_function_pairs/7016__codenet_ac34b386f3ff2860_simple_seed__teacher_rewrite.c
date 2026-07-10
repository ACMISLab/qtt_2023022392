/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7016
 * Dataset record id: teacher::codenet_ac34b386f3ff2860_simple_seed::grounded_direct_v1
 * sample_id: codenet_ac34b386f3ff2860_simple_seed
 * split: val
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
int simple_seed(int h, int w, const int *feld, int *temp, unsigned int bit, int *tera) {
    int count = 0;
    int cells = h * w;
    int limit = cells;
    if (h + 1 > limit) limit = h + 1;
    for (int i = 0; i < limit; ++i) {
        if (i < cells) {
            int y = i / w + 1;
            int x = i % w + 1;
            int pos = y * (w + 1) + x;
            temp[pos] = feld[pos];
        }
        if (i <= h && i < 32 && (bit & (1u << i))) {
            tera[count] = i;
            ++count;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int h, int w, const int *feld, int *temp, unsigned int bit, int *tera)
{
    int count = 0;
    int cells = h * w;
    int limit = cells;
    if (h + 1 > limit) limit = h + 1;
    int row_stride = w + 1;

    int i = 0;
    int upto = (limit < 32) ? limit : 32;
    for (; i < upto; ++i) {
        if (i < cells) {
            int y = i / w + 1;
            int x = i % w + 1;
            int pos = y * row_stride + x;
            temp[pos] = feld[pos];
        }
        if (i <= h && (bit & (1u << i))) {
            tera[count] = i;
            ++count;
        }
    }

    if (i < cells && w > 0 && h > 0) {
        int cur = i;
        int y = cur / w + 1;
        int x = cur % w + 1;

        int remaining = cells - cur;

        int row_rem = w - (x - 1);
        int first_n = (remaining < row_rem) ? remaining : row_rem;

        {
            int pos = y * row_stride + x;
            const int32_t *src = (const int32_t *)feld + pos;
            int32_t *dst = (int32_t *)temp + pos;

            int off = 0;
            while (off < first_n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(first_n - off));
                vint32m1_t v = __riscv_vle32_v_i32m1(src + off, vl);
                __riscv_vse32_v_i32m1(dst + off, v, vl);
                off += (int)vl;
            }
        }

        cur += first_n;
        remaining -= first_n;
        y += 1;

        while (remaining > 0) {
            int row_n = (remaining < w) ? remaining : w;
            int pos = y * row_stride + 1;

            const int32_t *src = (const int32_t *)feld + pos;
            int32_t *dst = (int32_t *)temp + pos;

            int off = 0;
            while (off < row_n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(row_n - off));
                vint32m1_t v = __riscv_vle32_v_i32m1(src + off, vl);
                __riscv_vse32_v_i32m1(dst + off, v, vl);
                off += (int)vl;
            }

            remaining -= row_n;
            y += 1;
        }
    } else {
        for (; i < limit; ++i) {
            if (i < cells) {
                int y = i / w + 1;
                int x = i % w + 1;
                int pos = y * row_stride + x;
                temp[pos] = feld[pos];
            }
            if (i <= h && i < 32 && (bit & (1u << i))) {
                tera[count] = i;
                ++count;
            }
        }
    }

    return count;
}
