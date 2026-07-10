/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6767
 * Dataset record id: teacher::codenet_45134f7d88c2c370_simple_seed::grounded_direct_v1
 * sample_id: codenet_45134f7d88c2c370_simple_seed
 * split: val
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
void minsort(int *restrict a, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = i; j > 0; --j) {
            int left = a[j - 1];
            int right = a[j];
            int swap = (left < right);
            a[j - 1] = swap ? right : left;
            a[j] = swap ? left : right;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void minsort(int *restrict a, int n)
{
    for (int i = 1; i < n; ++i) {
        int x = a[i];

        if (a[i - 1] >= x) {
            continue;
        }

        int p;
        if (a[0] < x) {
            p = 0;
        } else {
            int lo = 0;
            int hi = i;
            while (lo < hi) {
                int mid = lo + ((hi - lo) >> 1);
                if (a[mid] < x) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            p = lo;
            if (p == i) {
                continue;
            }
        }

        int remaining = i - p;
        int k = i - 1;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            int start = k - (int)vl + 1;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + start), vl);
            __riscv_vse32_v_i32m1((int32_t *)(a + start + 1), v, vl);
            k -= (int)vl;
            remaining -= (int)vl;
        }

        a[p] = x;
    }
}
