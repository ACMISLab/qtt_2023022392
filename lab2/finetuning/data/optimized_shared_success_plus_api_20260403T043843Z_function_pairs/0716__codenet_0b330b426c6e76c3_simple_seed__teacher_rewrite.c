/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0716
 * Dataset record id: teacher::codenet_0b330b426c6e76c3_simple_seed::grounded_direct_v1
 * sample_id: codenet_0b330b426c6e76c3_simple_seed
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
int count_masked_paths(int h, int w, const int *mas, int *cnted) {
    for (int i = 1; i < h; ++i) {
        if (mas[i * w] != 0) {
            cnted[i * w] = cnted[(i - 1) * w];
        }
    }
    for (int i = 1; i < h; ++i) {
        for (int j = 1; j < w; ++j) {
            if (mas[i * w + j] != 0) {
                cnted[i * w + j] = cnted[(i - 1) * w + j] + cnted[i * w + (j - 1)];
            }
        }
    }
    return cnted[(h - 1) * w + (w - 1)];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_masked_paths(int h, int w, const int *mas, int *cnted)
{
    const int32_t *mas32 = (const int32_t *)mas;
    int32_t *cnt32 = (int32_t *)cnted;

    for (int i = 1; i < h; ++i) {
        int idx = i * w;
        if (mas32[idx] != 0) {
            cnt32[idx] = cnt32[idx - w];
        }
    }

    int32_t tmp[256];
    for (int i = 1; i < h; ++i) {
        int row = i * w;
        int prev = row - w;

        int j = 1;
        while (j < w) {
            if (mas32[row + j] == 0) {
                ++j;
                continue;
            }

            int run_start = j;
            do {
                ++j;
            } while (j < w && mas32[row + j] != 0);
            int run_end = j;

            int32_t carry = cnt32[row + run_start - 1];

            int pos = run_start;
            while (pos < run_end) {
                int remaining = run_end - pos;
                size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining < 256 ? remaining : 256));

                vint32m1_t above_v = __riscv_vle32_v_i32m1((const int32_t *)(cnt32 + prev + pos), vl);
                __riscv_vse32_v_i32m1(tmp, above_v, vl);

                for (size_t offset = 1; offset < vl; offset <<= 1) {
                    size_t len = vl - offset;
                    vint32m1_t hi = __riscv_vle32_v_i32m1(tmp + (int)offset, len);
                    vint32m1_t lo = __riscv_vle32_v_i32m1(tmp, len);
                    vint32m1_t sum = __riscv_vadd_vv_i32m1(hi, lo, len);
                    __riscv_vse32_v_i32m1(tmp + (int)offset, sum, len);
                }

                vint32m1_t ps = __riscv_vle32_v_i32m1(tmp, vl);
                vint32m1_t out = __riscv_vadd_vx_i32m1(ps, carry, vl);
                __riscv_vse32_v_i32m1(cnt32 + row + pos, out, vl);

                carry = (int32_t)(carry + tmp[(int)(vl - 1)]);
                pos += (int)vl;
            }
        }
    }

    return cnt32[(h - 1) * w + (w - 1)];
}
