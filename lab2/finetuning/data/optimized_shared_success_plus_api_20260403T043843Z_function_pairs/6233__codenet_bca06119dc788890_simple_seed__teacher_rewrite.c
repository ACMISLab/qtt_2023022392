/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6233
 * Dataset record id: teacher::codenet_bca06119dc788890_simple_seed::whitelist_strict_v1
 * sample_id: codenet_bca06119dc788890_simple_seed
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
void ISortMin(int *restrict a, int L) {
    for (int i = 1; i < L; ++i) {
        int v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > v) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void ISortMin(int *restrict a, int L)
{
    if (L <= 1) return;

    for (int i = 1; i < L; ++i) {
        int v = a[i];

        int j = i - 1;
        if (a[j] <= v) continue;

        int k = 0;
        while (j >= 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(j + 1));
            int start = (j + 1) - (int)vl;

            const int32_t *p = (const int32_t *)(a + start);
            vint32m1_t x = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(x, (int32_t)v, vl);

            size_t pop = __riscv_vcpop_m_b32(m_gt, vl);
            if (pop == vl) {
                j = start - 1;
                continue;
            }

            long first = __riscv_vfirst_m_b32(m_gt, vl);
            if (first < 0) {
                k = j + 1;
            } else {
                k = start + (int)first;
            }
            break;
        }

        int count = i - k;
        while (count > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            int offset = count - (int)vl;

            const int32_t *src = (const int32_t *)(a + k + offset);
            int32_t *dst = (int32_t *)(a + k + offset + 1);

            vint32m1_t x = __riscv_vle32_v_i32m1(src, vl);
            __riscv_vse32_v_i32m1(dst, x, vl);

            count = offset;
        }

        a[k] = v;
    }
}
