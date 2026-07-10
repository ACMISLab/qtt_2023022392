/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5413
 * Dataset record id: teacher::codenet_d77661a10a4d7fea_variant_a::grounded_direct_v1
 * sample_id: codenet_d77661a10a4d7fea_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_fp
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
int upsert_strided_stat(int *keys, float *sums, int *counts, int capacity, int *size, const float *data, int length, int stride, int key) {
    if (!keys || !sums || !counts || !size || !data || capacity <= 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    int n = *size;
    if (n < 0) n = 0;
    if (n > capacity) n = capacity;
    *size = n;

    float partial = 0.0f;
    int samples = 0;
    for (int i = 0; i < length; i += stride) {
        partial += data[i];
        ++samples;
    }
    if (samples == 0) {
        return -1;
    }
    float avg = partial / (float)samples;

    for (int i = 0; i < n; ++i) {
        if (keys[i] == key) {
            sums[i] += avg;
            counts[i] += 1;
            if (counts[i] > 8 && sums[i] < 0.0f) {
                sums[i] = 0.0f;
            }
            return i;
        }
    }

    if (n < capacity) {
        keys[n] = key;
        sums[n] = avg;
        counts[n] = 1;
        *size = n + 1;
        return n;
    }

    int replace = 0;
    for (int i = 1; i < capacity; ++i) {
        if (counts[i] < counts[replace] || (counts[i] == counts[replace] && sums[i] < sums[replace])) {
            replace = i;
        }
    }

    keys[replace] = key;
    sums[replace] = avg;
    counts[replace] = 1;
    return replace;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int upsert_strided_stat(int *keys, float *sums, int *counts, int capacity, int *size, const float *data, int length, int stride, int key)
{
    if (!keys || !sums || !counts || !size || !data || capacity <= 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    int n = *size;
    if (n < 0) n = 0;
    if (n > capacity) n = capacity;
    *size = n;

    int samples = ((length - 1) / stride) + 1;
    if (samples == 0) {
        return -1;
    }

    float partial;
    if (stride == 1) {
        size_t n = (size_t)length;
        size_t vlmax = __riscv_vsetvl_e32m1(n);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        for (size_t i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1(n - i);
            vfloat32m1_t v = __riscv_vle32_v_f32m1(data + i, vl);
            vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
            i += vl;
        }
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        partial = __riscv_vfmv_f_s_f32m1_f32(vsum);
    } else {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
        size_t n = (size_t)samples;
        size_t vlmax = __riscv_vsetvl_e32m1(n);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int processed = 0;
        while (processed < samples) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(samples - processed));
            const float *base = data + (ptrdiff_t)processed * (ptrdiff_t)stride;
            vfloat32m1_t v = __riscv_vlse32_v_f32m1(base, byte_stride, vl);
            vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
            processed += (int)vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        partial = __riscv_vfmv_f_s_f32m1_f32(vsum);
    }

    float avg = partial / (float)samples;

    for (int i = 0; i < n; ++i) {
        if (keys[i] == key) {
            sums[i] += avg;
            counts[i] += 1;
            if (counts[i] > 8 && sums[i] < 0.0f) {
                sums[i] = 0.0f;
            }
            return i;
        }
    }

    if (n < capacity) {
        keys[n] = key;
        sums[n] = avg;
        counts[n] = 1;
        *size = n + 1;
        return n;
    }

    int replace = 0;
    for (int i = 1; i < capacity; ++i) {
        if (counts[i] < counts[replace] || (counts[i] == counts[replace] && sums[i] < sums[replace])) {
            replace = i;
        }
    }

    keys[replace] = key;
    sums[replace] = avg;
    counts[replace] = 1;
    return replace;
}
