/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7160
 * Dataset record id: teacher::codenet_fa2693758947b412_variant_a::grounded_direct_v1
 * sample_id: codenet_fa2693758947b412_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int clear_connected_stride(char *arr, int n, int seed, int stride, char replacement) {
    if (!arr || n <= 0 || seed < 0 || seed >= n || stride == 0) {
        return 0;
    }

    int step = stride > 0 ? stride : -stride;
    char target = arr[seed];
    if (target == replacement) {
        return 0;
    }

    int left = seed;
    int right = seed;

    while (left - step >= 0 && arr[left - step] == target) {
        left -= step;
    }
    while (right + step < n && arr[right + step] == target) {
        right += step;
    }

    int cleared = 0;
    for (int i = left; i <= right; i += step) {
        if (arr[i] == target) {
            arr[i] = replacement;
            cleared += 1;
        }
    }

    return cleared;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_connected_stride(char *arr, int n, int seed, int stride, char replacement)
{
    if (!arr || n <= 0 || seed < 0 || seed >= n || stride == 0) {
        return 0;
    }

    int step = stride > 0 ? stride : -stride;
    char target = arr[seed];
    if (target == replacement) {
        return 0;
    }

    int left = seed;
    int right = seed;

    while (left - step >= 0 && arr[left - step] == target) {
        left -= step;
    }
    while (right + step < n && arr[right + step] == target) {
        right += step;
    }

    int span = right - left;
    int count = span / step + 1;

    ptrdiff_t byte_stride = (ptrdiff_t)step;

    for (int idx = 0; idx < count; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(count - idx));
        const vint8m1_t vrep = __riscv_vmv_v_x_i8m1((int8_t)replacement, vl);
        __riscv_vsse8_v_i8m1((int8_t *)(arr + left + idx * step), byte_stride, vrep, vl);
        idx += (int)vl;
    }

    return count;
}
