/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4348
 * Dataset record id: teacher::codenet_a6fd099a01e2e5fa_variant_a::grounded_direct_v1
 * sample_id: codenet_a6fd099a01e2e5fa_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int count_satisfied_slots_strided(const int *capacity, const int *used, int *work, int n, int stride, int additional_units) {
    if (!capacity || !used || !work || n <= 0 || stride <= 0) {
        return 0;
    }

    if (additional_units < 0) {
        additional_units = 0;
    }

    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int need = capacity[idx] - used[idx];
        work[i] = need > 0 ? need : 0;
    }

    for (int i = 1; i < n; ++i) {
        int key = work[i];
        int j = i - 1;
        while (j >= 0 && work[j] > key) {
            work[j + 1] = work[j];
            --j;
        }
        work[j + 1] = key;
    }

    int filled = 0;
    long long consumed = 0;
    for (int i = 0; i < n; ++i) {
        int need = work[i];
        if (consumed + (long long)need > (long long)additional_units) {
            break;
        }
        consumed += need;
        ++filled;
    }

    return filled;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_satisfied_slots_strided(const int *capacity, const int *used, int *work, int n, int stride, int additional_units)
{
    if (!capacity || !used || !work || n <= 0 || stride <= 0) {
        return 0;
    }

    if (additional_units < 0) {
        additional_units = 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int *cap_ptr = capacity + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int *used_ptr = used + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t vcap = __riscv_vlse32_v_i32m1((const int32_t *)cap_ptr, byte_stride, vl);
        vint32m1_t vused = __riscv_vlse32_v_i32m1((const int32_t *)used_ptr, byte_stride, vl);
        vint32m1_t vdef = __riscv_vsub_vv_i32m1(vcap, vused, vl);
        vint32m1_t vneed = __riscv_vmax_vx_i32m1(vdef, 0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(work + i), vneed, vl);

        i += (int)vl;
    }

    for (int i = 1; i < n; ++i) {
        int key = work[i];
        int j = i - 1;
        while (j >= 0 && work[j] > key) {
            work[j + 1] = work[j];
            --j;
        }
        work[j + 1] = key;
    }

    int filled = 0;
    long long consumed = 0;
    for (int i = 0; i < n; ++i) {
        int need = work[i];
        if (consumed + (long long)need > (long long)additional_units) {
            break;
        }
        consumed += need;
        ++filled;
    }

    return filled;
}
