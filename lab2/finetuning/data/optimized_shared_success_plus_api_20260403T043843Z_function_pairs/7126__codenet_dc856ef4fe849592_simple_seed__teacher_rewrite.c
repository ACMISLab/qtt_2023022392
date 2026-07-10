/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7126
 * Dataset record id: teacher::codenet_dc856ef4fe849592_simple_seed::grounded_direct_v1
 * sample_id: codenet_dc856ef4fe849592_simple_seed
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
int min_adjacent_diff_desc(int *restrict v, int n) {
    if (n <= 1) {
        return 0;
    }

    for (int i = 1; i < n; ++i) {
        int key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] < key) {
            v[j + 1] = v[j];
            --j;
        }
        v[j + 1] = key;
    }

    int mini = v[0] - v[1];
    for (int i = 1; i < n - 1; ++i) {
        int d = v[i] - v[i + 1];
        mini = (d < mini) ? d : mini;
    }

    return mini;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_adjacent_diff_desc(int *restrict v, int n)
{
    if (n <= 1) {
        return 0;
    }

    int32_t *arr = (int32_t *)v;

    for (int i = 1; i < n; ++i) {
        int32_t key = arr[i];

        int low = 0;
        int high = i;
        while (low < high) {
            int mid = low + ((high - low) >> 1);
            if (arr[mid] < key) {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        int pos = low;

        int remaining = i - pos;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            const int32_t *src = arr + pos + remaining - (int)vl;
            int32_t *dst = (int32_t *)(src + 1);
            vint32m1_t data = __riscv_vle32_v_i32m1(src, vl);
            __riscv_vse32_v_i32m1(dst, data, vl);
            remaining -= (int)vl;
        }

        arr[pos] = key;
    }

    int mini = (int)(arr[0] - arr[1]);

    const int32_t i32_max = (int32_t)0x7fffffff;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(n - 1));
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(i32_max, vlmax);

    int i = 1;
    while (i < n - 1) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)((n - 1) - i));
        vint32m1_t va = __riscv_vle32_v_i32m1(arr + i, vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1(arr + i + 1, vl);
        vint32m1_t vd = __riscv_vsub_vv_i32m1(va, vb, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vd, vl);
        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(i32_max, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
    int vec_min = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    mini = (vec_min < mini) ? vec_min : mini;

    return mini;
}
